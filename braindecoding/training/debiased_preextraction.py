"""冻结 Stage-1 CNN 特征预提取、缓存键计算、静态视界表构建与 GPU 驻留打包。"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from braindecoding.config import cache_root
from braindecoding.training.debiased_losses import (
    DEFAULT_CAUSAL_PREROLL_SHIFT_SECONDS,
    DEFAULT_SIAMESE_SHIFT_SECONDS,
    _normalize_shift_mode,
)
from braindecoding.training.word_encoder_training import (
    _wrap_progress,
    resolve_amp_dtype,
)

def _load_preextracted_pt(path: Path) -> Any:
    """优先使用 mmap=True 只读加载大型预提取 .pt 缓存，避免 12GB RAM 环境加载多错位缓存时 OOM。"""
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _alloc_disk_memmap_tensor(
    memmap_dir: Path,
    name: str,
    shape: tuple[int, int],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, np.memmap]:
    """在本地临时盘创建 memmap 支持的 CPU 张量（兼容 float16 / bfloat16 / float32），几乎零主机 RAM 占用。"""
    memmap_dir.mkdir(parents=True, exist_ok=True)
    file_path = memmap_dir / f"{name}.bin"
    if dtype == torch.float16:
        mm = np.memmap(file_path, dtype=np.float16, mode="w+", shape=shape)
        tensor = torch.from_numpy(mm)
    elif dtype == torch.bfloat16:
        mm = np.memmap(file_path, dtype=np.uint16, mode="w+", shape=shape)
        tensor = torch.from_numpy(mm).view(torch.bfloat16)
    else:
        mm = np.memmap(file_path, dtype=np.float32, mode="w+", shape=shape)
        tensor = torch.from_numpy(mm)
    return tensor, mm


def _as_disk_dtype_no_copy(tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    return tensor if tensor.dtype == target_dtype else tensor.to(dtype=target_dtype)


def _resolve_preextract_batch_size(batch_size: int, device: torch.device) -> int:
    """根据显存容量为预提取选择安全高效的批大小（<20GB 如 T4 上限 512 防显存抖动）。"""
    bs = max(1, int(batch_size))
    if device.type == "cuda":
        try:
            total_mem_gb = float(
                torch.cuda.get_device_properties(device).total_memory
            ) / float(1024 ** 3)
            if total_mem_gb < 20.0:
                bs = min(bs, 512)
        except Exception:
            pass
    return bs


def _extract_stage1_batch(
    model,
    signals: torch.Tensor,
    subject_indices: torch.Tensor,
    *,
    return_pre_head: bool,
    return_raw_h_bins: bool,
    project_h_bins_fn,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """统一提取单个批次的冻结 Stage-1 特征 (z_norm, h_pre_or_None, h_bins_or_proj_or_None)。"""
    ctx = getattr(model, "context_transformer", None)
    bins_only = bool(
        ctx is not None and getattr(ctx, "bins_only_extra_features", False)
    )
    need_bins = bool(return_raw_h_bins or project_h_bins_fn is not None)
    if (
        bins_only
        and need_bins
        and hasattr(model.brain_encoder, "encode_with_trunk_bins")
    ):
        bin_steps = int(getattr(ctx, "neighbor_bin_steps", 10))
        z_raw, h_bins = model.brain_encoder.encode_with_trunk_bins(
            signals, subject_indices, bin_steps=bin_steps
        )
        z = F.normalize(z_raw, dim=-1)
        h_bins_out = h_bins if return_raw_h_bins else project_h_bins_fn(h_bins)
        return z, None, h_bins_out
    if (return_pre_head or need_bins) and hasattr(
        model.brain_encoder, "encode_with_pre_head"
    ):
        z_raw, h_pre_raw, h_bins = model.brain_encoder.encode_with_pre_head(
            signals, subject_indices
        )
        z = F.normalize(z_raw, dim=-1)
        h_pre = h_pre_raw if return_pre_head else None
        if return_raw_h_bins:
            h_bins_out = h_bins
        elif project_h_bins_fn is not None:
            h_bins_out = project_h_bins_fn(h_bins)
        else:
            h_bins_out = None
        return z, h_pre, h_bins_out
    z = F.normalize(model.brain_encoder(signals, subject_indices), dim=-1)
    h_pre = z if return_pre_head else None
    return z, h_pre, None


def _can_use_recording_grouped_fast_extract(dataset_obj) -> bool:
    """检查 Dataset 是否可安全启用按录音整段载入 + 设备端向量化切窗的极速预提取路径。"""
    from braindecoding.data.word_window_dataset import WordWindowDataset

    if not isinstance(dataset_obj, WordWindowDataset):
        return False
    if type(dataset_obj).read_meg is not WordWindowDataset.read_meg:
        return False
    if bool(getattr(dataset_obj, "zero_meg", False)):
        return False
    if hasattr(dataset_obj, "extract_cnn_embeddings_gpu"):
        return False
    return (
        hasattr(dataset_obj, "_signal_path_strs")
        and hasattr(dataset_obj, "_window_starts")
        and hasattr(dataset_obj, "_subject_index_tensors")
        and hasattr(dataset_obj, "_recording_ids")
    )


def _extract_word_window_dataset_multi_shift_fast(
    model,
    dataset_obj,
    *,
    shifts: Iterable[float],
    device: torch.device,
    batch_size: int = 512,
    amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    shift_mode: str = "deterministic_circular",
    preroll_seconds: float = 45.0,
    show_progress: bool = True,
    progress_desc: str = "Pre-extract [Fast Recording GPU]",
    return_pre_head: bool = False,
    return_raw_h_bins: bool = False,
    project_h_bins_fn=None,
    store_dtype: torch.dtype | None = None,
    memmap_dir: Path | None = None,
    memmap_threshold_bytes: int = 1024 * 1024 * 1024,
) -> tuple[
    dict[float, torch.Tensor],
    dict[float, torch.Tensor | None],
    dict[float, torch.Tensor | None],
]:
    """按录音单遍顺序载入信号并在目标设备上向量化切窗，同时提取一个或多个时间错位条件。

    相比 ``DataLoader(num_workers=0)`` 逐事件从磁盘 mmap 做 306 行跨页切片：
    - 每条录音（约 40 MB）仅顺序读盘并传输至 GPU **一次**（Clean + 5 路错位共享同一录音张量，I/O 降 6~36x）；
    - 窗口切片、基线扣除与截断全部在 GPU 向量化完成（零 CPU/IPC 瓶颈）；
    - 同一录音内所有样本同属一名受试者，自动触发 ``SpatialChannelMerger`` / ``SubjectLinear`` 单被试直乘快路径；
    - 数值结果与 ``WordWindowDataset.read_meg`` 保持严格一致。
    """
    from braindecoding.data.word_window_dataset import (
        _apply_causal_moving_average_highpass_full,
        apply_causal_butterworth_highpass,
        open_derived_signal,
    )

    model.brain_encoder.eval()
    eff_amp_dtype = resolve_amp_dtype(amp_dtype)
    use_amp = (
        bool(amp)
        and device.type == "cuda"
        and eff_amp_dtype in {torch.float16, torch.bfloat16}
    )
    if store_dtype is None:
        if use_amp and eff_amp_dtype == torch.bfloat16:
            store_dtype = torch.bfloat16
        elif use_amp and eff_amp_dtype == torch.float16:
            store_dtype = torch.float16
        else:
            store_dtype = torch.float32

    shift_list: list[float] = []
    seen_shifts: set[float] = set()
    for raw_s in shifts:
        f_s = float(raw_s)
        if f_s not in seen_shifts:
            seen_shifts.add(f_s)
            shift_list.append(f_s)
    if not shift_list:
        return {}, {}, {}

    norm_mode = _normalize_shift_mode(shift_mode) or "deterministic_circular"
    sr_hz = float(getattr(dataset_obj, "sampling_rate_hz", 50.0))
    win_len = int(dataset_obj.window_samples)
    effective_baseline = min(int(dataset_obj._baseline_samples), win_len)
    clamp_val = float(dataset_obj._clamp)
    strict_bounds = bool(getattr(dataset_obj, "_strict_window_bounds", False))
    win_offset_sec = float(getattr(dataset_obj, "_window_offset_seconds", 0.0))
    butter_active = bool(getattr(dataset_obj, "_butterworth_active", False))
    ma_active = bool(getattr(dataset_obj, "_moving_avg_active", False))
    hp_samples = int(getattr(dataset_obj, "_causal_highpass_samples", 0))
    preloaded_map = getattr(dataset_obj, "_preloaded_signals", None) or {}

    need_preroll_neg = False
    min_neg_shift = 0.0
    for f_s in shift_list:
        s_samp = int(round(f_s * sr_hz))
        if s_samp != 0 and norm_mode == "preroll":
            if s_samp > 0:
                raise ValueError(
                    "Pre-Roll 因果移位模式仅允许严格过去移位 (temporal_shift_seconds <= 0)。"
                )
            need_preroll_neg = True
            if f_s < min_neg_shift:
                min_neg_shift = f_s

    orig_shift_sec = getattr(dataset_obj, "temporal_shift_seconds", 0.0)
    orig_shift_samp = getattr(dataset_obj, "temporal_shift_samples", 0)
    orig_shift_mode = getattr(dataset_obj, "shift_mode", "deterministic_circular")
    orig_preroll_sec = getattr(dataset_obj, "preroll_seconds", 45.0)

    n_total = len(dataset_obj)
    need_stage1_extras = bool(
        return_pre_head or return_raw_h_bins or project_h_bins_fn is not None
    )
    has_pre_head = hasattr(model.brain_encoder, "encode_with_pre_head")
    eff_bs = _resolve_preextract_batch_size(batch_size, device)

    # 按信号文件路径分组（保留每个事件原始行号，兼容任意排序与跨录音切分）
    path_to_rows: dict[str, list[int]] = {}
    for row_idx, path_str in enumerate(dataset_obj._signal_path_strs):
        path_to_rows.setdefault(path_str, []).append(row_idx)
    rec_groups: list[tuple[str, np.ndarray]] = [
        (p, np.asarray(rows, dtype=np.int64)) for p, rows in path_to_rows.items()
    ]

    z_by_shift: dict[float, torch.Tensor | None] = {s: None for s in shift_list}
    pre_by_shift: dict[float, torch.Tensor | None] = {s: None for s in shift_list}
    bins_by_shift: dict[float, torch.Tensor | None] = {s: None for s in shift_list}
    elem_bytes = 2 if store_dtype in {torch.float16, torch.bfloat16} else 4

    def _alloc_shift_buf(kind: str, shift_val: float, feat_dim: int) -> torch.Tensor:
        est_total_bytes = int(n_total) * int(feat_dim) * int(elem_bytes) * max(1, len(shift_list))
        if memmap_dir is not None and est_total_bytes >= int(memmap_threshold_bytes):
            safe_s = f"{shift_val:+.2f}".replace("+", "p").replace("-", "m").replace(".", "_")
            tensor, _ = _alloc_disk_memmap_tensor(
                Path(memmap_dir),
                f"{kind}_{safe_s}",
                (n_total, int(feat_dim)),
                store_dtype,
            )
            return tensor
        return torch.empty(
            (n_total, int(feat_dim)),
            dtype=store_dtype,
            device="cpu",
        )

    try:
        if need_preroll_neg and hasattr(dataset_obj, "ensure_preroll_buffers"):
            dataset_obj.ensure_preroll_buffers(
                min_neg_shift,
                shift_mode="preroll",
                preroll_seconds=float(preroll_seconds),
            )

        offsets_gpu = torch.arange(win_len, device=device, dtype=torch.long)
        iterable, pbar = _wrap_progress(
            rec_groups,
            enabled=show_progress,
            desc=progress_desc,
            total=len(rec_groups),
        )
        try:
            with torch.inference_mode():
                for path_str, row_idx_np in iterable:
                    n_rec = int(len(row_idx_np))
                    if n_rec == 0:
                        continue
                    preloaded = preloaded_map.get(path_str)
                    raw_rec = None
                    if preloaded is not None:
                        clean_np = np.asarray(preloaded, dtype=np.float32)
                        rec_len = int(clean_np.shape[1])
                    else:
                        raw_rec = open_derived_signal(path_str)
                        rec_len = int(raw_rec.shape[1])
                        if butter_active:
                            clean_np = apply_causal_butterworth_highpass(
                                raw_rec,
                                sampling_rate_hz=sr_hz,
                                cutoff_hz=dataset_obj.causal_highpass_hz,
                                order=dataset_obj.causal_highpass_order,
                            )
                        elif ma_active:
                            clean_np = _apply_causal_moving_average_highpass_full(
                                raw_rec,
                                highpass_samples=hp_samples,
                            )
                        else:
                            clean_np = np.array(raw_rec, dtype=np.float32, copy=True)

                    c_dim = int(clean_np.shape[0])
                    if not clean_np.flags.writeable or not clean_np.flags.c_contiguous:
                        clean_np = np.array(clean_np, dtype=np.float32, copy=True)
                    clean_gpu = torch.from_numpy(clean_np).to(
                        device=device, non_blocking=False
                    )

                    combined_gpu: torch.Tensor | None = None
                    buf_len = 0
                    if need_preroll_neg:
                        preroll_np = dataset_obj._get_preroll_for_index(
                            int(row_idx_np[0])
                        )
                        buf_len = int(preroll_np.shape[1])
                        if not butter_active and not ma_active:
                            preroll_gpu = torch.from_numpy(
                                np.array(preroll_np, dtype=np.float32, copy=True)
                            ).to(device=device, non_blocking=False)
                            combined_gpu = torch.cat([preroll_gpu, clean_gpu], dim=1)
                            del preroll_gpu
                        else:
                            if raw_rec is None:
                                raw_rec = open_derived_signal(path_str)
                            combined_raw = np.concatenate(
                                [
                                    np.asarray(preroll_np, dtype=np.float32),
                                    np.asarray(raw_rec, dtype=np.float32),
                                ],
                                axis=1,
                            )
                            if butter_active:
                                combined_filt = apply_causal_butterworth_highpass(
                                    combined_raw,
                                    sampling_rate_hz=sr_hz,
                                    cutoff_hz=dataset_obj.causal_highpass_hz,
                                    order=dataset_obj.causal_highpass_order,
                                )
                            else:
                                combined_filt = _apply_causal_moving_average_highpass_full(
                                    combined_raw,
                                    highpass_samples=hp_samples,
                                )
                            combined_gpu = torch.from_numpy(
                                np.ascontiguousarray(combined_filt, dtype=np.float32)
                            ).to(device=device, non_blocking=False)
                            del combined_raw, combined_filt

                    starts_base = dataset_obj._window_starts[row_idx_np].astype(
                        np.int64, copy=True
                    )
                    out_of_bounds = (starts_base < 0) | (
                        starts_base + win_len > rec_len
                    )
                    if np.any(out_of_bounds):
                        if (
                            strict_bounds
                            and win_len == 50
                            and win_offset_sec == 0.0
                        ):
                            raise ValueError(
                                "词窗口超出 canonical continuous signal。"
                            )
                        np.clip(
                            starts_base, 0, rec_len - win_len, out=starts_base
                        )

                    row_idx_t_cpu = torch.from_numpy(row_idx_np)
                    subj_rec_cpu = dataset_obj._subject_index_tensors.index_select(
                        0, row_idx_t_cpu
                    )

                    for f_s in shift_list:
                        s_samp = int(round(f_s * sr_hz))
                        if s_samp == 0:
                            src_gpu = clean_gpu
                            shift_starts_np = starts_base
                        elif norm_mode == "preroll":
                            assert combined_gpu is not None
                            v_starts = buf_len + starts_base + s_samp
                            if int(v_starts.min()) < 0:
                                raise IndexError(
                                    f"Pre-Roll 缓冲区长度不足：min_raw_start={int(starts_base.min() + s_samp)}, buf_len={buf_len}"
                                )
                            src_gpu = combined_gpu
                            shift_starts_np = v_starts
                        else:
                            valid_span = rec_len - win_len + 1
                            if valid_span <= 2 * win_len:
                                raise ValueError(
                                    "连续信号长度不足以执行非重叠时间错位对照。"
                                )
                            sh_starts = (starts_base + s_samp) % valid_span
                            too_close = np.abs(sh_starts - starts_base) < win_len
                            if np.any(too_close):
                                step = win_len if s_samp > 0 else -win_len
                                sh_starts[too_close] = (
                                    sh_starts[too_close] + step
                                ) % valid_span
                            src_gpu = clean_gpu
                            shift_starts_np = sh_starts

                        for pos in range(0, n_rec, eff_bs):
                            end = min(pos + eff_bs, n_rec)
                            b_cur = end - pos
                            starts_t = torch.from_numpy(
                                shift_starts_np[pos:end]
                            ).to(device=device, dtype=torch.long)
                            flat_idx = (
                                starts_t.unsqueeze(1) + offsets_gpu.unsqueeze(0)
                            ).reshape(-1)
                            signals = (
                                src_gpu.index_select(1, flat_idx)
                                .view(c_dim, b_cur, win_len)
                                .permute(1, 0, 2)
                                .contiguous()
                            )
                            if effective_baseline > 0:
                                signals.sub_(
                                    signals[:, :, :effective_baseline].mean(
                                        dim=-1, keepdim=True
                                    )
                                )
                            signals.clamp_(-clamp_val, clamp_val)
                            subj_t = subj_rec_cpu[pos:end].to(
                                device=device, non_blocking=False
                            )

                            with torch.autocast(
                                device_type=device.type,
                                dtype=eff_amp_dtype,
                                enabled=use_amp,
                            ):
                                if need_stage1_extras:
                                    z, h_pre, h_bins_out = _extract_stage1_batch(
                                        model,
                                        signals,
                                        subj_t,
                                        return_pre_head=return_pre_head,
                                        return_raw_h_bins=return_raw_h_bins,
                                        project_h_bins_fn=project_h_bins_fn,
                                    )
                                else:
                                    z = F.normalize(
                                        model.brain_encoder(signals, subj_t),
                                        dim=-1,
                                    )
                                    h_pre = None
                                    h_bins_out = None

                            z_cpu = z.to(device="cpu", dtype=store_dtype)
                            chunk_rows = row_idx_np[pos:end]
                            is_contig = bool(
                                b_cur == 1
                                or int(chunk_rows[-1] - chunk_rows[0] + 1) == b_cur
                                and np.all(np.diff(chunk_rows) == 1)
                            )
                            if z_by_shift[f_s] is None:
                                z_by_shift[f_s] = _alloc_shift_buf(
                                    "z", f_s, int(z_cpu.shape[-1])
                                )
                            if is_contig:
                                r0 = int(chunk_rows[0])
                                z_by_shift[f_s][r0 : r0 + b_cur].copy_(z_cpu)
                            else:
                                z_by_shift[f_s].index_copy_(
                                    0, row_idx_t_cpu[pos:end], z_cpu
                                )

                            if return_pre_head and h_pre is not None:
                                pre_cpu = h_pre.to(device="cpu", dtype=store_dtype)
                                if pre_by_shift[f_s] is None:
                                    pre_by_shift[f_s] = _alloc_shift_buf(
                                        "pre", f_s, int(pre_cpu.shape[-1])
                                    )
                                if is_contig:
                                    r0 = int(chunk_rows[0])
                                    pre_by_shift[f_s][r0 : r0 + b_cur].copy_(pre_cpu)
                                else:
                                    pre_by_shift[f_s].index_copy_(
                                        0, row_idx_t_cpu[pos:end], pre_cpu
                                    )

                            if h_bins_out is not None:
                                bins_cpu = h_bins_out.to(
                                    device="cpu", dtype=store_dtype
                                )
                                if bins_by_shift[f_s] is None:
                                    bins_by_shift[f_s] = _alloc_shift_buf(
                                        "bins", f_s, int(bins_cpu.shape[-1])
                                    )
                                if is_contig:
                                    r0 = int(chunk_rows[0])
                                    bins_by_shift[f_s][r0 : r0 + b_cur].copy_(
                                        bins_cpu
                                    )
                                else:
                                    bins_by_shift[f_s].index_copy_(
                                        0, row_idx_t_cpu[pos:end], bins_cpu
                                    )

                    del clean_gpu
                    if combined_gpu is not None:
                        del combined_gpu
        finally:
            if pbar is not None:
                pbar.close()
    finally:
        if hasattr(dataset_obj, "temporal_shift_seconds"):
            dataset_obj.temporal_shift_seconds = orig_shift_sec
        if hasattr(dataset_obj, "temporal_shift_samples"):
            dataset_obj.temporal_shift_samples = orig_shift_samp
        if hasattr(dataset_obj, "shift_mode"):
            dataset_obj.shift_mode = orig_shift_mode
        if hasattr(dataset_obj, "preroll_seconds"):
            dataset_obj.preroll_seconds = orig_preroll_sec

    out_z = {
        s: (
            buf
            if buf is not None
            else torch.empty((0, 0), dtype=store_dtype, device="cpu")
        )
        for s, buf in z_by_shift.items()
    }
    return out_z, pre_by_shift, bins_by_shift


def _extract_single_dataset_cnn_embeddings(
    model,
    dataset_obj,
    *,
    device: torch.device,
    batch_size: int = 512,
    amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    temporal_shift_seconds: float = 0.0,
    shift_mode: str = "deterministic_circular",
    preroll_seconds: float = 45.0,
    show_progress: bool = True,
    progress_desc: str = "Pre-extract CNN",
    out_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    """在固定 temporal_shift_seconds 下按原始行序提取 Stage-1 CNN 归一化输出向量 [N, D]。"""
    model.brain_encoder.eval()
    eff_amp_dtype = resolve_amp_dtype(amp_dtype)
    if _can_use_recording_grouped_fast_extract(dataset_obj):
        z_map, _, _ = _extract_word_window_dataset_multi_shift_fast(
            model,
            dataset_obj,
            shifts=(float(temporal_shift_seconds),),
            device=device,
            batch_size=int(batch_size),
            amp=bool(amp),
            amp_dtype=eff_amp_dtype,
            shift_mode=shift_mode,
            preroll_seconds=float(preroll_seconds),
            show_progress=show_progress,
            progress_desc=progress_desc,
            store_dtype=torch.float32,
        )
        result = z_map[float(temporal_shift_seconds)]
        if out_tensor is not None:
            out_tensor.copy_(result, non_blocking=False)
            return out_tensor
        return result

    orig_shift_sec = getattr(dataset_obj, "temporal_shift_seconds", 0.0)
    orig_shift_samp = getattr(dataset_obj, "temporal_shift_samples", 0)
    orig_shift_mode = getattr(dataset_obj, "shift_mode", "deterministic_circular")
    orig_preroll_sec = getattr(dataset_obj, "preroll_seconds", 45.0)
    sr_hz = float(getattr(dataset_obj, "sampling_rate_hz", 50.0))
    norm_mode = _normalize_shift_mode(shift_mode) or "deterministic_circular"

    try:
        if hasattr(dataset_obj, "shift_mode"):
            dataset_obj.shift_mode = norm_mode
        if hasattr(dataset_obj, "preroll_seconds"):
            dataset_obj.preroll_seconds = float(preroll_seconds)
        if hasattr(dataset_obj, "temporal_shift_seconds"):
            dataset_obj.temporal_shift_seconds = float(temporal_shift_seconds)
        if hasattr(dataset_obj, "temporal_shift_samples"):
            dataset_obj.temporal_shift_samples = int(
                round(float(temporal_shift_seconds) * sr_hz)
            )
        if (
            abs(float(temporal_shift_seconds)) > 1e-9
            and norm_mode == "preroll"
            and hasattr(dataset_obj, "ensure_preroll_buffers")
        ):
            dataset_obj.ensure_preroll_buffers(
                float(temporal_shift_seconds),
                shift_mode="preroll",
                preroll_seconds=float(preroll_seconds),
            )

        if device.type == "cuda" and hasattr(
            dataset_obj, "extract_cnn_embeddings_gpu"
        ):
            return dataset_obj.extract_cnn_embeddings_gpu(
                model,
                device=device,
                batch_size=int(batch_size),
                amp=bool(amp),
                amp_dtype=eff_amp_dtype,
                show_progress=show_progress,
                progress_desc=progress_desc,
                progress_wrap=_wrap_progress,
                out_tensor=out_tensor,
            )

        loader = DataLoader(
            dataset_obj,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        use_amp = (
            bool(amp)
            and device.type == "cuda"
            and eff_amp_dtype in {torch.float16, torch.bfloat16}
        )
        chunks: list[torch.Tensor] = []
        iterable, pbar = _wrap_progress(
            loader,
            enabled=show_progress,
            desc=progress_desc,
            total=len(loader),
        )
        try:
            with torch.inference_mode():
                for batch in iterable:
                    signal_key = "meg" if "meg" in batch else "eeg"
                    signals = batch[signal_key].to(device, non_blocking=True)
                    subject_indices = batch["subject_index"].to(
                        device, non_blocking=True
                    )
                    with torch.autocast(
                        device_type=device.type,
                        dtype=eff_amp_dtype,
                        enabled=use_amp,
                    ):
                        z = F.normalize(
                            model.brain_encoder(signals, subject_indices), dim=-1
                        )
                    chunks.append(z.float().cpu())
        finally:
            if pbar is not None:
                pbar.close()
    finally:
        if hasattr(dataset_obj, "temporal_shift_seconds"):
            dataset_obj.temporal_shift_seconds = orig_shift_sec
        if hasattr(dataset_obj, "temporal_shift_samples"):
            dataset_obj.temporal_shift_samples = orig_shift_samp
        if hasattr(dataset_obj, "shift_mode"):
            dataset_obj.shift_mode = orig_shift_mode
        if hasattr(dataset_obj, "preroll_seconds"):
            dataset_obj.preroll_seconds = orig_preroll_sec

    result = torch.cat(chunks, dim=0)
    if out_tensor is not None:
        out_tensor.copy_(result, non_blocking=False)
        return out_tensor
    return result


def _extract_single_dataset_stage1_features(
    model,
    dataset_obj,
    *,
    device: torch.device,
    batch_size: int = 512,
    amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    temporal_shift_seconds: float = 0.0,
    shift_mode: str = "deterministic_circular",
    preroll_seconds: float = 45.0,
    show_progress: bool = True,
    progress_desc: str = "Pre-extract Stage-1",
    return_pre_head: bool = True,
    return_raw_h_bins: bool = False,
    project_h_bins_fn=None,
    store_dtype: torch.dtype | None = None,
    memmap_dir: Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """单遍提取冻结 Stage-1 的 (z_norm, h_pre, h_bins_or_proj)，支持真实 MEG 极速录音路径与合成脉冲流 GPU 快路径。"""
    model.brain_encoder.eval()
    eff_amp_dtype = resolve_amp_dtype(amp_dtype)
    if _can_use_recording_grouped_fast_extract(dataset_obj):
        f_s = float(temporal_shift_seconds)
        z_map, pre_map, bins_map = _extract_word_window_dataset_multi_shift_fast(
            model,
            dataset_obj,
            shifts=(f_s,),
            device=device,
            batch_size=int(batch_size),
            amp=bool(amp),
            amp_dtype=eff_amp_dtype,
            shift_mode=shift_mode,
            preroll_seconds=float(preroll_seconds),
            show_progress=show_progress,
            progress_desc=progress_desc,
            return_pre_head=bool(return_pre_head),
            return_raw_h_bins=bool(return_raw_h_bins),
            project_h_bins_fn=project_h_bins_fn,
            store_dtype=store_dtype,
            memmap_dir=memmap_dir,
        )
        return z_map[f_s], pre_map[f_s], bins_map[f_s]

    orig_shift_sec = getattr(dataset_obj, "temporal_shift_seconds", 0.0)
    orig_shift_samp = getattr(dataset_obj, "temporal_shift_samples", 0)
    orig_shift_mode = getattr(dataset_obj, "shift_mode", "deterministic_circular")
    orig_preroll_sec = getattr(dataset_obj, "preroll_seconds", 45.0)
    sr_hz = float(getattr(dataset_obj, "sampling_rate_hz", 50.0))
    norm_mode = _normalize_shift_mode(shift_mode) or "deterministic_circular"

    try:
        if hasattr(dataset_obj, "shift_mode"):
            dataset_obj.shift_mode = norm_mode
        if hasattr(dataset_obj, "preroll_seconds"):
            dataset_obj.preroll_seconds = float(preroll_seconds)
        if hasattr(dataset_obj, "temporal_shift_seconds"):
            dataset_obj.temporal_shift_seconds = float(temporal_shift_seconds)
        if hasattr(dataset_obj, "temporal_shift_samples"):
            dataset_obj.temporal_shift_samples = int(
                round(float(temporal_shift_seconds) * sr_hz)
            )
        if (
            abs(float(temporal_shift_seconds)) > 1e-9
            and norm_mode == "preroll"
            and hasattr(dataset_obj, "ensure_preroll_buffers")
        ):
            dataset_obj.ensure_preroll_buffers(
                float(temporal_shift_seconds),
                shift_mode="preroll",
                preroll_seconds=float(preroll_seconds),
            )

        if device.type == "cuda" and hasattr(
            dataset_obj, "extract_cnn_embeddings_gpu"
        ):
            return dataset_obj.extract_cnn_embeddings_gpu(
                model,
                device=device,
                batch_size=int(batch_size),
                amp=bool(amp),
                amp_dtype=eff_amp_dtype,
                show_progress=show_progress,
                progress_desc=progress_desc,
                progress_wrap=_wrap_progress,
                return_pre_head=bool(return_pre_head),
                return_raw_h_bins=bool(return_raw_h_bins),
                project_h_bins_fn=project_h_bins_fn,
            )

        loader = DataLoader(
            dataset_obj,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        use_amp = (
            bool(amp)
            and device.type == "cuda"
            and eff_amp_dtype in {torch.float16, torch.bfloat16}
        )
        z_chunks: list[torch.Tensor] = []
        pre_chunks: list[torch.Tensor] = []
        bins_chunks: list[torch.Tensor] = []
        has_pre_head = hasattr(model.brain_encoder, "encode_with_pre_head")
        store_dtype = (
            torch.bfloat16
            if (use_amp and eff_amp_dtype == torch.bfloat16)
            else (
                torch.float16
                if (use_amp and eff_amp_dtype == torch.float16)
                else torch.float32
            )
        )
        iterable, pbar = _wrap_progress(
            loader,
            enabled=show_progress,
            desc=progress_desc,
            total=len(loader),
        )
        try:
            with torch.inference_mode():
                for batch in iterable:
                    signal_key = "meg" if "meg" in batch else "eeg"
                    signals = batch[signal_key].to(device, non_blocking=True)
                    subject_indices = batch["subject_index"].to(
                        device, non_blocking=True
                    )
                    with torch.autocast(
                        device_type=device.type,
                        dtype=eff_amp_dtype,
                        enabled=use_amp,
                    ):
                        z, h_pre, h_bins_out = _extract_stage1_batch(
                            model,
                            signals,
                            subject_indices,
                            return_pre_head=bool(return_pre_head),
                            return_raw_h_bins=bool(return_raw_h_bins),
                            project_h_bins_fn=project_h_bins_fn,
                        )
                    z_chunks.append(z.to(device="cpu", dtype=store_dtype))
                    if return_pre_head and h_pre is not None:
                        pre_chunks.append(h_pre.to(device="cpu", dtype=store_dtype))
                    if h_bins_out is not None:
                        bins_chunks.append(
                            h_bins_out.to(device="cpu", dtype=store_dtype)
                        )
        finally:
            if pbar is not None:
                pbar.close()
    finally:
        if hasattr(dataset_obj, "temporal_shift_seconds"):
            dataset_obj.temporal_shift_seconds = orig_shift_sec
        if hasattr(dataset_obj, "temporal_shift_samples"):
            dataset_obj.temporal_shift_samples = orig_shift_samp
        if hasattr(dataset_obj, "shift_mode"):
            dataset_obj.shift_mode = orig_shift_mode
        if hasattr(dataset_obj, "preroll_seconds"):
            dataset_obj.preroll_seconds = orig_preroll_sec

    z_all = torch.cat(z_chunks, dim=0)
    pre_all = torch.cat(pre_chunks, dim=0) if pre_chunks else None
    bins_all = torch.cat(bins_chunks, dim=0) if bins_chunks else None
    return z_all, pre_all, bins_all


def _extract_static_dataset_metadata(
    dataset_obj,
    device: torch.device,
) -> dict:
    """提取 Dataset 行级静态张量（目标词嵌入、受试者索引、句组索引、词起始秒数等），免除训练期逐样本查表。"""
    onset_seconds: torch.Tensor
    if hasattr(dataset_obj, "_words") and hasattr(
        dataset_obj, "_embedding_tensors"
    ):
        words = list(dataset_obj._words)
        # 通过词表去重张量 [V, D] + 索引在目标设备展开 targets，避免 70 万行在 CPU 分配 ~2.9 GB 临时内存
        vocab_words = list(dataset_obj._embedding_tensors.keys())
        word_to_vid = {w: i for i, w in enumerate(vocab_words)}
        vocab_bank = torch.stack(
            [dataset_obj._embedding_tensors[w] for w in vocab_words], dim=0
        ).to(device=device, dtype=torch.float32)
        word_vids = torch.as_tensor(
            [word_to_vid[w] for w in words], dtype=torch.long, device=device
        )
        targets = vocab_bank.index_select(0, word_vids)
        del vocab_bank, word_vids
        subject_indices = dataset_obj._subject_index_tensors.to(
            device=device, dtype=torch.long
        )
        sentence_indices = dataset_obj._sentence_index_tensors.to(
            device=device, dtype=torch.long
        )
        event_ids = list(dataset_obj._event_ids)
        recording_ids = (
            list(dataset_obj._recording_ids)
            if hasattr(dataset_obj, "_recording_ids")
            else [
                str(dataset_obj[idx].get("recording_id", ""))
                for idx in range(len(dataset_obj))
            ]
        )
        if hasattr(dataset_obj, "_onset_second_tensors"):
            onset_seconds = dataset_obj._onset_second_tensors.to(
                device=device, dtype=torch.float32
            )
        elif hasattr(dataset_obj, "_onset_seconds"):
            onset_seconds = torch.from_numpy(
                np.asarray(dataset_obj._onset_seconds, dtype=np.float32)
            ).to(device=device, dtype=torch.float32)
        elif hasattr(dataset_obj, "table") and "onset_seconds" in dataset_obj.table.columns:
            onset_seconds = torch.from_numpy(
                dataset_obj.table["onset_seconds"].to_numpy(dtype=np.float32)
            ).to(device=device, dtype=torch.float32)
        else:
            onset_seconds = torch.arange(
                len(words), device=device, dtype=torch.float32
            ) * 0.35
    else:
        words = []
        target_list = []
        subj_list = []
        sent_list = []
        onset_list = []
        event_ids = []
        recording_ids = []
        for idx in range(len(dataset_obj)):
            sample = dataset_obj[idx]
            words.append(str(sample["word"]))
            target_list.append(sample["text_embedding"].float())
            subj_list.append(int(sample["subject_index"]))
            sent_list.append(int(sample["sentence_index"]))
            onset_val = sample.get("onset_seconds")
            onset_list.append(
                float(onset_val.item() if isinstance(onset_val, torch.Tensor) else onset_val)
                if onset_val is not None
                else float(idx) * 0.35
            )
            event_ids.append(str(sample["event_id"]))
            recording_ids.append(str(sample.get("recording_id", "")))
        targets = torch.stack(target_list, dim=0).to(
            device=device, dtype=torch.float32
        )
        subject_indices = torch.as_tensor(
            subj_list, device=device, dtype=torch.long
        )
        sentence_indices = torch.as_tensor(
            sent_list, device=device, dtype=torch.long
        )
        onset_seconds = torch.as_tensor(
            onset_list, device=device, dtype=torch.float32
        )

    return {
        "targets": targets,
        "subject_indices": subject_indices,
        "sentence_indices": sentence_indices,
        "onset_seconds": onset_seconds,
        "words": words,
        "event_ids": event_ids,
        "recording_ids": recording_ids,
    }


def _preextracted_cache_path(
    *,
    dataset: str,
    subset_tag: str,
    word_ckpt_sha256: str,
    window_seconds: float,
    window_start_offset_seconds: float,
    shift_seconds: list[float],
    train_len: int,
    val_len: int,
    shift_mode: str = "deterministic_circular",
    preroll_seconds: float = 45.0,
    baseline_seconds: float = 0.5,
    causal_highpass_seconds: float = 0.0,
    causal_highpass_mode: str = "moving_average",
    causal_highpass_hz: float = 0.5,
    causal_highpass_order: int = 2,
    clamp: float = 5.0,
    feature_profile: str | None = None,
) -> Path:
    norm_mode = _normalize_shift_mode(shift_mode) or "deterministic_circular"
    hp_mode = str(causal_highpass_mode or "moving_average").strip().lower()
    sig_payload = {
        "version": "preextracted_frozen_cnn_v1",
        "dataset": str(dataset),
        "subset_tag": str(subset_tag),
        "word_ckpt_sha256": str(word_ckpt_sha256),
        "window_seconds": round(float(window_seconds), 6),
        "window_start_offset_seconds": round(
            float(window_start_offset_seconds), 6
        ),
        "shift_seconds": [round(float(s), 4) for s in shift_seconds],
        "train_len": int(train_len),
        "val_len": int(val_len),
    }
    if norm_mode != "deterministic_circular" and shift_seconds:
        sig_payload["shift_mode"] = norm_mode
        sig_payload["preroll_seconds"] = round(float(preroll_seconds), 4)
    if not np.isclose(float(baseline_seconds), 0.5, atol=1e-6):
        sig_payload["baseline_seconds"] = round(float(baseline_seconds), 6)
    if hp_mode != "moving_average":
        sig_payload["causal_highpass_mode"] = hp_mode
        sig_payload["causal_highpass_hz"] = round(float(causal_highpass_hz), 6)
        sig_payload["causal_highpass_order"] = int(causal_highpass_order)
    elif float(causal_highpass_seconds) > 1e-6:
        sig_payload["causal_highpass_seconds"] = round(
            float(causal_highpass_seconds), 6
        )
    if not np.isclose(float(clamp), 5.0, atol=1e-6):
        sig_payload["clamp"] = round(float(clamp), 6)
    if feature_profile:
        sig_payload["feature_profile"] = str(feature_profile)
    digest = hashlib.sha256(
        json.dumps(sig_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    win_tag = f"win{float(window_seconds):.2f}s".replace(".", "p")
    env_pre_dir = os.environ.get("BRAINDECODING_PREEXTRACTED_DIR", "").strip()
    base_dir = (
        Path(env_pre_dir)
        if env_pre_dir
        else (cache_root() / "preextracted_cnn")
    )
    cache_dir = base_dir / str(dataset)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{subset_tag}_{win_tag}_{digest}.pt"


def _build_static_revision_train_table(
    model,
    sentence_indices: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor] | None:
    """在训练开始前一次性构建全数据集行级局部修订窗口 GPU 静态查表 [N, H, L_max]。

    当 preserve_complete_groups=True 且 cutoff_policy='all' 时，每个训练步无需任何
    CPU/Python 循环即可直接在 GPU 显存中完成 Clean 与 Shifted 分支的 2D 窗口索引。
    """
    if not getattr(model, "prefix_revision_enabled", False):
        return None

    horizons = tuple(int(d) for d in getattr(model, "prefix_revision_horizons", (0, 1, 2)))
    num_horizons = len(horizons)
    history_radius = getattr(model, "prefix_revision_history_radius", 2)
    n_rows = int(len(sentence_indices))

    groups = model._ordered_groups(sentence_indices)
    max_win_len = (
        max((len(g) for g in groups), default=1)
        if history_radius is None
        else int(history_radius) + max(horizons, default=0) + 1
    )
    win_idx_np = np.full((n_rows, num_horizons, max_win_len), n_rows, dtype=np.int64)
    mask_np = np.zeros((n_rows, num_horizons, max_win_len), dtype=np.bool_)
    target_col_np = np.zeros((n_rows, num_horizons), dtype=np.int64)
    valid_delay_np = np.zeros((n_rows, num_horizons), dtype=np.bool_)
    unique_win_np = np.zeros((n_rows, num_horizons), dtype=np.bool_)
    group_pos_np = np.zeros(n_rows, dtype=np.int64)

    for indices in groups:
        g_len = len(indices)
        for cutoff, global_row in enumerate(indices):
            group_pos_np[global_row] = cutoff
            prev_bounds: tuple[int, int] | None = None
            for h_idx, delay in enumerate(horizons):
                target_pos = cutoff - delay
                if target_pos < 0:
                    continue
                start, stop, target_offset = model._revision_window_bounds(
                    target_pos, delay, g_len
                )
                w = indices[start:stop]
                w_len = len(w)
                win_idx_np[global_row, h_idx, :w_len] = w
                mask_np[global_row, h_idx, :w_len] = True
                target_col_np[global_row, h_idx] = int(target_offset)
                valid_delay_np[global_row, h_idx] = True
                if (start, stop) != prev_bounds:
                    unique_win_np[global_row, h_idx] = True
                    prev_bounds = (start, stop)

    idx_dtype = torch.int32 if n_rows < (1 << 31) - 1 else torch.long
    return {
        "row_win_global_idx": torch.from_numpy(win_idx_np).to(
            device=device, dtype=idx_dtype
        ),
        "row_win_mask": torch.from_numpy(mask_np).to(
            device=device, dtype=torch.bool
        ),
        "row_target_col": torch.from_numpy(target_col_np).to(
            device=device, dtype=torch.long
        ),
        "row_valid_delay": torch.from_numpy(valid_delay_np).to(
            device=device, dtype=torch.bool
        ),
        "row_is_unique_win": torch.from_numpy(unique_win_np).to(
            device=device, dtype=torch.bool
        ),
        "row_group_pos": torch.from_numpy(group_pos_np).to(
            device=device, dtype=torch.long
        ),
        "horizons_tensor": torch.as_tensor(
            horizons, device=device, dtype=torch.long
        ),
    }


def _build_static_revision_eval_table(
    model,
    sentence_indices: torch.Tensor,
    device: torch.device,
) -> dict[int, dict[str, torch.Tensor]] | None:
    """在训练开始前一次性构建验证集/评估集各延迟视野的 GPU 静态窗口查表。"""
    if not getattr(model, "prefix_revision_enabled", False):
        return None

    horizons = tuple(int(d) for d in getattr(model, "prefix_revision_horizons", (0, 1, 2)))
    history_radius = getattr(model, "prefix_revision_history_radius", 2)
    n_rows = int(len(sentence_indices))
    groups = model._ordered_groups(sentence_indices)
    max_group_len = max((len(g) for g in groups), default=1)
    avail_masks = model.revision_availability_masks(sentence_indices)

    table_by_delay: dict[int, dict[str, torch.Tensor]] = {}
    for delay in horizons:
        max_w_len = (
            max_group_len
            if history_radius is None
            else int(history_radius) + int(delay) + 1
        )
        win_idx_np = np.full((n_rows, max_w_len), n_rows, dtype=np.int64)
        mask_np = np.zeros((n_rows, max_w_len), dtype=np.bool_)
        target_col_np = np.zeros(n_rows, dtype=np.int64)
        step_offset_np = np.zeros(n_rows, dtype=np.int64)

        for indices in groups:
            g_len = len(indices)
            for position, global_row in enumerate(indices):
                start, stop, target_offset = model._revision_window_bounds(
                    position, delay, g_len
                )
                w = indices[start:stop]
                w_len = len(w)
                win_idx_np[global_row, :w_len] = w
                mask_np[global_row, :w_len] = True
                target_col_np[global_row] = int(target_offset)
                step_offset_np[global_row] = int(stop - 1 - position)

        idx_dtype = torch.int32 if n_rows < (1 << 31) - 1 else torch.long
        table_by_delay[int(delay)] = {
            "win_global_idx": torch.from_numpy(win_idx_np).to(
                device=device, dtype=idx_dtype
            ),
            "win_mask": torch.from_numpy(mask_np).to(
                device=device, dtype=torch.bool
            ),
            "target_col": torch.from_numpy(target_col_np).to(
                device=device, dtype=torch.long
            ),
            "step_offset": torch.from_numpy(step_offset_np).to(
                device=device, dtype=torch.long
            ),
            "avail_mask": avail_masks[int(delay)].to(
                device=device, dtype=torch.bool
            ),
        }
    return table_by_delay


def _alloc_padded_gpu_feature_matrix(
    src_tensor: torch.Tensor,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """在目标设备上单次分配带尾部零填充行的连续特征矩阵，返回 (零拷贝切片视图, 填充张量)。"""
    n_rows, feat_dim = int(src_tensor.shape[0]), int(src_tensor.shape[1])
    padded = torch.zeros(
        (n_rows + 1, feat_dim), device=device, dtype=dtype
    )
    padded[:n_rows].copy_(src_tensor, non_blocking=False)
    return padded[:n_rows], padded


def _finalize_gpu_preextracted_bundle(
    model,
    train_ds,
    val_ds,
    train_clean_z: torch.Tensor,
    train_shifted_z: dict[float, torch.Tensor],
    val_clean_z: torch.Tensor,
    device: torch.device,
    *,
    cache_file: Path | None,
    loaded_from_disk: bool,
    elapsed: float,
    feature_dtype: torch.dtype = torch.float32,
    train_clean_self: torch.Tensor | None = None,
    train_shifted_self: dict[float, torch.Tensor] | None = None,
    val_clean_self: torch.Tensor | None = None,
    session_calibrated: bool = False,
    train_meta: dict | None = None,
    val_meta: dict | None = None,
) -> dict:
    """将预提取张量、尾部零填充视图及全数据集静态 GPU 窗口查表常驻于 GPU 显存（零冗余单份存储）。"""
    if train_meta is None:
        train_meta = _extract_static_dataset_metadata(train_ds, device)
    if val_meta is None:
        val_meta = _extract_static_dataset_metadata(val_ds, device)

    train_clean_z, train_clean_z_pad = _alloc_padded_gpu_feature_matrix(
        train_clean_z, device, dtype=feature_dtype
    )
    val_clean_z, val_clean_z_pad = _alloc_padded_gpu_feature_matrix(
        val_clean_z, device, dtype=feature_dtype
    )
    train_shifted_z_gpu: dict[float, torch.Tensor] = {}
    train_shifted_z_pad: dict[float, torch.Tensor] = {}
    for k in list(train_shifted_z.keys()):
        v_src = train_shifted_z.pop(k)
        v_unpad, v_pad = _alloc_padded_gpu_feature_matrix(
            v_src, device, dtype=feature_dtype
        )
        del v_src
        train_shifted_z_gpu[float(k)] = v_unpad
        train_shifted_z_pad[float(k)] = v_pad
    train_shifted_z = train_shifted_z_gpu

    train_clean_self_gpu: torch.Tensor | None = None
    train_clean_self_pad: torch.Tensor | None = None
    val_clean_self_gpu: torch.Tensor | None = None
    val_clean_self_pad: torch.Tensor | None = None
    train_shifted_self_gpu: dict[float, torch.Tensor] = {}
    train_shifted_self_pad: dict[float, torch.Tensor] = {}
    if train_clean_self is not None:
        train_clean_self_gpu, train_clean_self_pad = (
            _alloc_padded_gpu_feature_matrix(
                train_clean_self, device, dtype=feature_dtype
            )
        )
    if val_clean_self is not None:
        val_clean_self_gpu, val_clean_self_pad = (
            _alloc_padded_gpu_feature_matrix(
                val_clean_self, device, dtype=feature_dtype
            )
        )
    if train_shifted_self:
        for k in list(train_shifted_self.keys()):
            s_src = train_shifted_self.pop(k)
            s_unpad, s_pad = _alloc_padded_gpu_feature_matrix(
                s_src, device, dtype=feature_dtype
            )
            del s_src
            train_shifted_self_gpu[float(k)] = s_unpad
            train_shifted_self_pad[float(k)] = s_pad

    train_static_rev = _build_static_revision_train_table(
        model, train_meta["sentence_indices"], device
    )
    val_static_rev = _build_static_revision_eval_table(
        model, val_meta["sentence_indices"], device
    )
    train_meta["clean_z_pad"] = train_clean_z_pad
    if train_clean_self_gpu is not None:
        train_meta["clean_self_all"] = train_clean_self_gpu
        train_meta["clean_self_pad"] = train_clean_self_pad
    val_meta["clean_z_pad"] = val_clean_z_pad
    val_meta["static_revision_table"] = val_static_rev
    if val_clean_self_gpu is not None:
        val_meta["clean_self_all"] = val_clean_self_gpu
        val_meta["clean_self_pad"] = val_clean_self_pad

    total_vram_bytes = (
        train_clean_z_pad.numel() * train_clean_z_pad.element_size()
        + val_clean_z_pad.numel() * val_clean_z_pad.element_size()
        + sum(t.numel() * t.element_size() for t in train_shifted_z_pad.values())
    )
    if train_clean_self_pad is not None:
        total_vram_bytes += (
            train_clean_self_pad.numel() * train_clean_self_pad.element_size()
        )
    if val_clean_self_pad is not None:
        total_vram_bytes += (
            val_clean_self_pad.numel() * val_clean_self_pad.element_size()
        )
    total_vram_bytes += sum(
        t.numel() * t.element_size() for t in train_shifted_self_pad.values()
    )
    vram_mb = total_vram_bytes / (1024.0 * 1024.0)
    src_tag = f"Loaded from {cache_file}" if loaded_from_disk else "Extracted & cached"
    extra_tag = ""
    if train_clean_self_gpu is not None:
        extra_tag += f", self_feat={int(train_clean_self_gpu.shape[-1])}d"
    if session_calibrated:
        extra_tag += ", causal_sess_cal=on"
    print(
        f" [Pre-Extract Cache] {src_tag} in {elapsed:.2f}s | "
        f"Resident in GPU VRAM ({device}): {vram_mb:.1f} MB "
        f"(train={len(train_ds):,}, shifts={len(train_shifted_z)}, val={len(val_ds):,}{extra_tag}; "
        f"raw MEG DataLoader & cnn(x) 100% bypassed)",
        flush=True,
    )
    return {
        "train_clean_z": train_clean_z,
        "train_clean_z_pad": train_clean_z_pad,
        "train_shifted_z": train_shifted_z,
        "train_shifted_z_pad": train_shifted_z_pad,
        "val_clean_z": val_clean_z,
        "val_clean_z_pad": val_clean_z_pad,
        "train_clean_self": train_clean_self_gpu,
        "train_clean_self_pad": train_clean_self_pad,
        "train_shifted_self": train_shifted_self_gpu,
        "train_shifted_self_pad": train_shifted_self_pad,
        "val_clean_self": val_clean_self_gpu,
        "val_clean_self_pad": val_clean_self_pad,
        "session_calibrated": bool(session_calibrated),
        "train_meta": train_meta,
        "val_meta": val_meta,
        "train_static_revision_table": train_static_rev,
        "val_static_revision_table": val_static_rev,
        "cache_file": str(cache_file) if cache_file is not None else None,
        "loaded_from_disk": bool(loaded_from_disk),
        "seconds": float(elapsed),
    }


def _export_stage1_calibration_buffers(ctx) -> dict:
    payload: dict[str, object] = {}
    if ctx is None:
        return payload
    for key in (
        "clean_input_mean",
        "pre_head_mean",
        "h_bins_mean",
        "h_bins_pca_proj",
        "h_bins_pca_scale",
    ):
        val = getattr(ctx, key, None)
        if isinstance(val, torch.Tensor):
            payload[key] = val.detach().float().cpu()
    return payload


@torch.no_grad()
def _restore_stage1_calibration_buffers(ctx, payload: dict | None) -> None:
    if ctx is None or not isinstance(payload, dict):
        return
    if (
        "clean_input_mean" in payload
        and hasattr(ctx, "set_clean_input_mean")
        and not bool(getattr(ctx, "clean_input_mean_ready", torch.tensor(False)).item())
    ):
        ctx.set_clean_input_mean(payload["clean_input_mean"])
    if (
        "pre_head_mean" in payload
        and hasattr(ctx, "set_pre_head_mean")
        and getattr(ctx, "pre_head_mean_ready", None) is not None
        and not bool(ctx.pre_head_mean_ready.item())
    ):
        ctx.set_pre_head_mean(payload["pre_head_mean"])
    if (
        "h_bins_pca_proj" in payload
        and getattr(ctx, "use_h_bins_pca", False)
        and getattr(ctx, "h_bins_pca_ready", None) is not None
        and not bool(ctx.h_bins_pca_ready.item())
    ):
        ctx.h_bins_mean.copy_(
            payload["h_bins_mean"].to(device=ctx.h_bins_mean.device, dtype=torch.float32)
        )
        ctx.h_bins_pca_proj.copy_(
            payload["h_bins_pca_proj"].to(
                device=ctx.h_bins_pca_proj.device, dtype=torch.float32
            )
        )
        ctx.h_bins_pca_scale.copy_(
            payload["h_bins_pca_scale"].to(
                device=ctx.h_bins_pca_scale.device, dtype=torch.float32
            )
        )
        ctx.h_bins_pca_ready.fill_(True)


def _preextract_with_prehead_or_session_calibration(
    model,
    train_ds,
    val_ds,
    *,
    dataset: str,
    subset_tag: str,
    word_ckpt_sha256: str,
    window_seconds: float,
    window_start_offset_seconds: float,
    shifts: list[float],
    norm_shift_mode: str,
    eff_preroll: float,
    eff_baseline: float,
    eff_causal_hp: float,
    eff_hp_mode: str,
    eff_hp_hz: float,
    eff_hp_order: int,
    eff_clamp: float,
    device: torch.device,
    batch_size: int,
    amp: bool,
    amp_dtype: torch.dtype,
    feature_dtype: torch.dtype,
    cache_to_disk: bool,
    show_progress: bool,
) -> dict:
    """支持 pre-head 解坍缩特征（h_pre + 可选 PCA(h_bins)）与在线因果会话校准的预提取快路径。"""
    ctx = getattr(model, "context_transformer", None)
    need_pre_head = bool(getattr(ctx, "uses_pre_head_features", False))
    bins_only = bool(
        need_pre_head and getattr(ctx, "bins_only_extra_features", False)
    )
    need_h_pre = bool(need_pre_head and not bins_only)
    need_bins_pca = bool(need_pre_head and getattr(ctx, "use_h_bins_pca", False))
    need_sess_cal = bool(getattr(ctx, "session_calibration_enabled", False))
    pca_dim = int(getattr(ctx, "h_bins_pca_dim", 0)) if need_bins_pca else 0
    m0 = float(getattr(ctx, "session_calibration_m0", 50.0))
    lag_gap = int(getattr(ctx, "session_calibration_lag_gap", 2))
    alpha_cal = float(getattr(ctx, "session_calibration_alpha", 1.0))
    if bins_only:
        bin_steps = int(getattr(ctx, "neighbor_bin_steps", 10))
        bin_dim = int(getattr(ctx, "bin_feature_dimension", 0))
        profile = (
            f"v1nbins_s{bin_steps}_d{bin_dim}_pca{pca_dim}"
            f"_sc{int(need_sess_cal)}_m0{m0:g}_g{lag_gap}_a{alpha_cal:g}"
        )
    else:
        profile = (
            f"op3a_pre{int(need_pre_head)}_pca{pca_dim}"
            f"_sc{int(need_sess_cal)}_m0{m0:g}_g{lag_gap}_a{alpha_cal:g}"
        )

    cache_file: Path | None = None
    if cache_to_disk and word_ckpt_sha256:
        cache_file = _preextracted_cache_path(
            dataset=dataset,
            subset_tag=subset_tag,
            word_ckpt_sha256=word_ckpt_sha256,
            window_seconds=window_seconds,
            window_start_offset_seconds=window_start_offset_seconds,
            shift_seconds=shifts,
            train_len=len(train_ds),
            val_len=len(val_ds),
            shift_mode=norm_shift_mode,
            preroll_seconds=eff_preroll,
            baseline_seconds=eff_baseline,
            causal_highpass_seconds=eff_causal_hp,
            causal_highpass_mode=eff_hp_mode,
            causal_highpass_hz=eff_hp_hz,
            causal_highpass_order=eff_hp_order,
            clamp=eff_clamp,
            feature_profile=profile,
        )
        if cache_file.is_file():
            t0 = time.perf_counter()
            try:
                saved = _load_preextracted_pt(cache_file)
                has_self_ok = (not need_pre_head) or (
                    saved.get("train_clean_self") is not None
                    and saved.get("val_clean_self") is not None
                    and len(saved["train_clean_self"]) == len(train_ds)
                    and len(saved["val_clean_self"]) == len(val_ds)
                )
                if (
                    isinstance(saved, dict)
                    and saved.get("train_clean_z") is not None
                    and len(saved["train_clean_z"]) == len(train_ds)
                    and len(saved["val_clean_z"]) == len(val_ds)
                    and has_self_ok
                ):
                    _restore_stage1_calibration_buffers(
                        ctx, saved.get("stage1_buffers")
                    )
                    elapsed = time.perf_counter() - t0
                    t_clean = saved.pop("train_clean_z")
                    t_shifted = saved.pop("train_shifted_z", None) or {}
                    v_clean = saved.pop("val_clean_z")
                    t_self = saved.pop("train_clean_self", None)
                    t_self_sh = saved.pop("train_shifted_self", None) or {}
                    v_self = saved.pop("val_clean_self", None)
                    saved.clear()
                    del saved
                    return _finalize_gpu_preextracted_bundle(
                        model,
                        train_ds,
                        val_ds,
                        t_clean,
                        t_shifted,
                        v_clean,
                        device,
                        cache_file=cache_file,
                        loaded_from_disk=True,
                        elapsed=elapsed,
                        feature_dtype=feature_dtype,
                        train_clean_self=t_self,
                        train_shifted_self=t_self_sh,
                        val_clean_self=v_self,
                        session_calibrated=need_sess_cal,
                    )
            except Exception:
                pass

    t0 = time.perf_counter()
    train_meta = _extract_static_dataset_metadata(train_ds, device)
    val_meta = _extract_static_dataset_metadata(val_ds, device)
    eff_amp_dtype = resolve_amp_dtype(amp_dtype)
    z_disk_dtype = (
        torch.float16
        if (bool(amp) and device.type == "cuda" and eff_amp_dtype == torch.float16)
        else torch.bfloat16
    )

    donor_train_z_raw: torch.Tensor | None = None
    donor_val_z_raw: torch.Tensor | None = None
    donor_shifted_z_raw: dict[float, torch.Tensor] = {}
    if (not need_pre_head) and cache_to_disk and word_ckpt_sha256:
        raw_donor_candidates = [
            (
                _preextracted_cache_path(
                    dataset=dataset,
                    subset_tag=subset_tag,
                    word_ckpt_sha256=word_ckpt_sha256,
                    window_seconds=window_seconds,
                    window_start_offset_seconds=window_start_offset_seconds,
                    shift_seconds=list(shifts),
                    train_len=len(train_ds),
                    val_len=len(val_ds),
                    shift_mode=norm_shift_mode,
                    preroll_seconds=eff_preroll,
                    baseline_seconds=eff_baseline,
                    causal_highpass_seconds=eff_causal_hp,
                    causal_highpass_mode=eff_hp_mode,
                    causal_highpass_hz=eff_hp_hz,
                    causal_highpass_order=eff_hp_order,
                    clamp=eff_clamp,
                ),
                norm_shift_mode,
            ),
            (
                _preextracted_cache_path(
                    dataset=dataset,
                    subset_tag=subset_tag,
                    word_ckpt_sha256=word_ckpt_sha256,
                    window_seconds=window_seconds,
                    window_start_offset_seconds=window_start_offset_seconds,
                    shift_seconds=[],
                    train_len=len(train_ds),
                    val_len=len(val_ds),
                    shift_mode="deterministic_circular",
                    baseline_seconds=eff_baseline,
                    causal_highpass_seconds=eff_causal_hp,
                    causal_highpass_mode=eff_hp_mode,
                    causal_highpass_hz=eff_hp_hz,
                    causal_highpass_order=eff_hp_order,
                    clamp=eff_clamp,
                ),
                "deterministic_circular",
            ),
            (
                _preextracted_cache_path(
                    dataset=dataset,
                    subset_tag=subset_tag,
                    word_ckpt_sha256=word_ckpt_sha256,
                    window_seconds=window_seconds,
                    window_start_offset_seconds=window_start_offset_seconds,
                    shift_seconds=list(DEFAULT_CAUSAL_PREROLL_SHIFT_SECONDS),
                    train_len=len(train_ds),
                    val_len=len(val_ds),
                    shift_mode=norm_shift_mode,
                    preroll_seconds=eff_preroll,
                    baseline_seconds=eff_baseline,
                    causal_highpass_seconds=eff_causal_hp,
                    causal_highpass_mode=eff_hp_mode,
                    causal_highpass_hz=eff_hp_hz,
                    causal_highpass_order=eff_hp_order,
                    clamp=eff_clamp,
                ),
                norm_shift_mode,
            ),
            (
                _preextracted_cache_path(
                    dataset=dataset,
                    subset_tag=subset_tag,
                    word_ckpt_sha256=word_ckpt_sha256,
                    window_seconds=window_seconds,
                    window_start_offset_seconds=window_start_offset_seconds,
                    shift_seconds=list(DEFAULT_SIAMESE_SHIFT_SECONDS),
                    train_len=len(train_ds),
                    val_len=len(val_ds),
                    shift_mode="deterministic_circular",
                    baseline_seconds=eff_baseline,
                    causal_highpass_seconds=eff_causal_hp,
                    causal_highpass_mode=eff_hp_mode,
                    causal_highpass_hz=eff_hp_hz,
                    causal_highpass_order=eff_hp_order,
                    clamp=eff_clamp,
                ),
                "deterministic_circular",
            ),
        ]
        for donor_path, donor_mode in raw_donor_candidates:
            if not donor_path.is_file():
                continue
            try:
                donor = _load_preextracted_pt(donor_path)
                if (
                    isinstance(donor, dict)
                    and donor.get("train_clean_z") is not None
                    and len(donor["train_clean_z"]) == len(train_ds)
                    and len(donor["val_clean_z"]) == len(val_ds)
                ):
                    if donor_train_z_raw is None:
                        donor_train_z_raw = donor["train_clean_z"]
                        donor_val_z_raw = donor["val_clean_z"]
                    if donor_mode == norm_shift_mode and isinstance(
                        donor.get("train_shifted_z"), dict
                    ):
                        for sk, sv in donor["train_shifted_z"].items():
                            if (
                                len(sv) == len(train_ds)
                                and float(sk) not in donor_shifted_z_raw
                            ):
                                donor_shifted_z_raw[float(sk)] = sv
            except Exception:
                continue

    print(
        f" [Pre-Extract Cache] Extracting frozen Stage-1 features ({profile}; "
        f"Clean 0s + {len(shifts)} shifted conditions [{norm_shift_mode}])...",
        flush=True,
    )
    need_raw_bins_on_train = bool(
        need_bins_pca
        and (
            getattr(ctx, "h_bins_pca_ready", None) is None
            or not bool(ctx.h_bins_pca_ready.item())
        )
    )
    reused_raw_clean = (
        not need_pre_head
        and donor_train_z_raw is not None
        and donor_val_z_raw is not None
    )
    train_tmp_mmap = tempfile.TemporaryDirectory(prefix="braindecoding_preextract_tr_")
    try:
        if reused_raw_clean:
            train_z_raw = donor_train_z_raw
            train_h_pre_raw = None
            train_h_bins_obj = None
            print(
                " [Pre-Extract Cache] Reused raw Clean 0s (Train & Val) from matching Stage-1 cache "
                "and applied in-memory causal session calibration (zero CNN recomputation).",
                flush=True,
            )
        else:
            train_z_raw, train_h_pre_raw, train_h_bins_obj = (
                _extract_single_dataset_stage1_features(
                    model,
                    train_ds,
                    device=device,
                    batch_size=batch_size,
                    amp=amp,
                    amp_dtype=eff_amp_dtype,
                    temporal_shift_seconds=0.0,
                    shift_mode=norm_shift_mode,
                    preroll_seconds=eff_preroll,
                    show_progress=show_progress,
                    progress_desc=(
                        "Pre-extract [Train | Clean 0s + TrunkBins]"
                        if bins_only
                        else (
                            "Pre-extract [Train | Clean 0s + PreHead]"
                            if need_pre_head
                            else "Pre-extract [Train | Clean 0s]"
                        )
                    ),
                    return_pre_head=need_h_pre,
                    return_raw_h_bins=need_raw_bins_on_train,
                    project_h_bins_fn=(
                        ctx.project_h_bins
                        if (need_bins_pca and not need_raw_bins_on_train)
                        else None
                    ),
                    store_dtype=feature_dtype,
                    memmap_dir=(
                        Path(train_tmp_mmap.name)
                        if need_raw_bins_on_train
                        else None
                    ),
                )
            )

        # 严格仅基于训练集原始特征初始化均值与 Top-K PCA 基（绝不触碰 val/test）
        if (
            hasattr(ctx, "set_clean_input_mean")
            and not bool(
                getattr(ctx, "clean_input_mean_ready", torch.tensor(False)).item()
            )
        ):
            # 分块累计均值，避免将大型 memmap 一次性升为 float32 触发主机 RAM 峰值
            z_mean_acc = torch.zeros(
                int(train_z_raw.shape[-1]), dtype=torch.float64
            )
            n_z_tr = int(train_z_raw.shape[0])
            for s_i in range(0, n_z_tr, 16384):
                e_i = min(s_i + 16384, n_z_tr)
                z_mean_acc += train_z_raw[s_i:e_i].to(dtype=torch.float64).sum(dim=0)
            ctx.set_clean_input_mean((z_mean_acc / max(float(n_z_tr), 1.0)).float())
        if (
            need_h_pre
            and train_h_pre_raw is not None
            and hasattr(ctx, "set_pre_head_mean")
            and getattr(ctx, "pre_head_mean_ready", None) is not None
            and not bool(ctx.pre_head_mean_ready.item())
        ):
            ctx.set_pre_head_mean(train_h_pre_raw.float().mean(dim=0))

        train_h_bins_proj: torch.Tensor | None = None
        if need_bins_pca:
            if need_raw_bins_on_train and train_h_bins_obj is not None:
                ctx.fit_h_bins_pca(
                    train_h_bins_obj,
                    recording_ids=train_meta["recording_ids"],
                    subject_indices=train_meta["subject_indices"],
                    onset_seconds=train_meta["onset_seconds"],
                )
                # 分块线性投影后立即释放原始高维 h_bins（含 SSD memmap）节省内存
                proj_chunks: list[torch.Tensor] = []
                n_tr = int(train_h_bins_obj.shape[0])
                for s_i in range(0, n_tr, 16384):
                    e_i = min(s_i + 16384, n_tr)
                    proj_chunks.append(
                        ctx.project_h_bins(
                            train_h_bins_obj[s_i:e_i].to(device=device)
                        ).to(device="cpu", dtype=train_z_raw.dtype)
                    )
                train_h_bins_proj = torch.cat(proj_chunks, dim=0)
                del train_h_bins_obj, proj_chunks
                gc.collect()
            else:
                train_h_bins_proj = train_h_bins_obj

        if reused_raw_clean:
            val_z_raw = donor_val_z_raw
            val_h_pre_raw = None
            val_h_bins_proj = None
        else:
            val_z_raw, val_h_pre_raw, val_h_bins_proj = (
                _extract_single_dataset_stage1_features(
                    model,
                    val_ds,
                    device=device,
                    batch_size=batch_size,
                    amp=amp,
                    amp_dtype=eff_amp_dtype,
                    temporal_shift_seconds=0.0,
                    shift_mode=norm_shift_mode,
                    preroll_seconds=eff_preroll,
                    show_progress=show_progress,
                    progress_desc=(
                        "Pre-extract [Val   | Clean 0s + TrunkBins]"
                        if bins_only
                        else (
                            "Pre-extract [Val   | Clean 0s + PreHead]"
                            if need_pre_head
                            else "Pre-extract [Val   | Clean 0s]"
                        )
                    ),
                    return_pre_head=need_h_pre,
                    return_raw_h_bins=False,
                    project_h_bins_fn=(ctx.project_h_bins if need_bins_pca else None),
                    store_dtype=feature_dtype,
                )
            )
            # 顺带保存一份原始未校准 Clean 0s 缓存，供后续 R1/V1/R2 任意顺序运行直接复用
            if (not need_pre_head) and cache_to_disk and word_ckpt_sha256:
                try:
                    raw_clean_path = _preextracted_cache_path(
                        dataset=dataset,
                        subset_tag=subset_tag,
                        word_ckpt_sha256=word_ckpt_sha256,
                        window_seconds=window_seconds,
                        window_start_offset_seconds=window_start_offset_seconds,
                        shift_seconds=[],
                        train_len=len(train_ds),
                        val_len=len(val_ds),
                        shift_mode="deterministic_circular",
                        baseline_seconds=eff_baseline,
                        causal_highpass_seconds=eff_causal_hp,
                        causal_highpass_mode=eff_hp_mode,
                        causal_highpass_hz=eff_hp_hz,
                        causal_highpass_order=eff_hp_order,
                        clamp=eff_clamp,
                    )
                    if not raw_clean_path.is_file():
                        raw_tmp = raw_clean_path.with_suffix(".pt.tmp")
                        torch.save(
                            {
                                "word_ckpt_sha256": str(word_ckpt_sha256),
                                "shift_mode": "deterministic_circular",
                                "preroll_seconds": eff_preroll,
                                "train_clean_z": train_z_raw.to(dtype=z_disk_dtype),
                                "val_clean_z": val_z_raw.to(dtype=z_disk_dtype),
                                "train_shifted_z": {},
                            },
                            raw_tmp,
                        )
                        os.replace(raw_tmp, raw_clean_path)
                except Exception:
                    pass

        train_clean_z, train_clean_self = ctx.calibrate_stage1_features(
            train_z_raw,
            train_h_pre_raw,
            train_h_bins_proj,
            recording_ids=train_meta["recording_ids"],
            subject_indices=train_meta["subject_indices"],
            onset_seconds=train_meta["onset_seconds"],
        )
        # 确保返回张量不再依赖 train_tmp_mmap（memmap 清理前脱离底层文件句柄）
        if train_clean_z.data_ptr() == train_z_raw.data_ptr():
            train_clean_z = train_clean_z.clone()
        del train_z_raw, train_h_pre_raw, train_h_bins_proj
    finally:
        gc.collect()
        train_tmp_mmap.cleanup()

    val_clean_z, val_clean_self = ctx.calibrate_stage1_features(
        val_z_raw,
        val_h_pre_raw,
        val_h_bins_proj,
        recording_ids=val_meta["recording_ids"],
        subject_indices=val_meta["subject_indices"],
        onset_seconds=val_meta["onset_seconds"],
    )
    del val_z_raw, val_h_pre_raw, val_h_bins_proj

    train_shifted_z: dict[float, torch.Tensor] = {}
    train_shifted_self: dict[float, torch.Tensor] = {}
    missing_shifts_s1 = [
        float(s)
        for s in shifts
        if not ((not need_pre_head) and float(s) in donor_shifted_z_raw)
    ]
    extracted_shifts_z: dict[float, torch.Tensor] = {}
    extracted_shifts_pre: dict[float, torch.Tensor | None] = {}
    extracted_shifts_bins: dict[float, torch.Tensor | None] = {}
    s1_tmp_mmap = tempfile.TemporaryDirectory(prefix="braindecoding_preextract_s1_")
    try:
        if len(missing_shifts_s1) > 1 and _can_use_recording_grouped_fast_extract(train_ds):
            extracted_shifts_z, extracted_shifts_pre, extracted_shifts_bins = (
                _extract_word_window_dataset_multi_shift_fast(
                    model,
                    train_ds,
                    shifts=missing_shifts_s1,
                    device=device,
                    batch_size=batch_size,
                    amp=amp,
                    amp_dtype=eff_amp_dtype,
                    shift_mode=norm_shift_mode,
                    preroll_seconds=eff_preroll,
                    show_progress=show_progress,
                    progress_desc=f"Pre-extract [Train | {len(missing_shifts_s1)} shifts ({norm_shift_mode})]",
                    return_pre_head=need_h_pre,
                    return_raw_h_bins=False,
                    project_h_bins_fn=(ctx.project_h_bins if need_bins_pca else None),
                    store_dtype=feature_dtype,
                    memmap_dir=Path(s1_tmp_mmap.name),
                )
            )

        for shift_sec in shifts:
            f_sec = float(shift_sec)
            if (not need_pre_head) and f_sec in donor_shifted_z_raw:
                sh_z_raw = donor_shifted_z_raw.pop(f_sec)
                sh_h_pre_raw, sh_h_bins_proj = None, None
            elif f_sec in extracted_shifts_z:
                sh_z_raw = extracted_shifts_z.pop(f_sec)
                sh_h_pre_raw = extracted_shifts_pre.pop(f_sec, None)
                sh_h_bins_proj = extracted_shifts_bins.pop(f_sec, None)
            else:
                shift_label = (
                    f"{shift_sec:+.0f}s"
                    if abs(shift_sec - round(shift_sec)) < 1e-6
                    else f"{shift_sec:+.1f}s"
                )
                sh_z_raw, sh_h_pre_raw, sh_h_bins_proj = (
                    _extract_single_dataset_stage1_features(
                        model,
                        train_ds,
                        device=device,
                        batch_size=batch_size,
                        amp=amp,
                        amp_dtype=eff_amp_dtype,
                        temporal_shift_seconds=f_sec,
                        shift_mode=norm_shift_mode,
                        preroll_seconds=eff_preroll,
                        show_progress=show_progress,
                        progress_desc=f"Pre-extract [Train | Shift {shift_label} + {'TrunkBins' if bins_only else 'PreHead'}]",
                        return_pre_head=need_h_pre,
                        return_raw_h_bins=False,
                        project_h_bins_fn=(ctx.project_h_bins if need_bins_pca else None),
                        store_dtype=feature_dtype,
                    )
                )
            sh_z_cal, sh_self_cal = ctx.calibrate_stage1_features(
                sh_z_raw,
                sh_h_pre_raw,
                sh_h_bins_proj,
                recording_ids=train_meta["recording_ids"],
                subject_indices=train_meta["subject_indices"],
                onset_seconds=train_meta["onset_seconds"],
            )
            train_shifted_z[f_sec] = sh_z_cal
            if sh_self_cal is not None:
                train_shifted_self[f_sec] = sh_self_cal
            del sh_z_raw, sh_h_pre_raw, sh_h_bins_proj
    finally:
        extracted_shifts_z.clear()
        extracted_shifts_pre.clear()
        extracted_shifts_bins.clear()
        gc.collect()
        s1_tmp_mmap.cleanup()

    if cache_file is not None:
        try:
            tmp_file = cache_file.with_suffix(".pt.tmp")
            disk_payload = {
                "word_ckpt_sha256": str(word_ckpt_sha256),
                "shift_mode": norm_shift_mode,
                "preroll_seconds": eff_preroll,
                "feature_profile": profile,
                "stage1_buffers": _export_stage1_calibration_buffers(ctx),
                "train_clean_z": train_clean_z.to(dtype=z_disk_dtype),
                "val_clean_z": val_clean_z.to(dtype=z_disk_dtype),
                "train_shifted_z": {
                    float(k): v.to(dtype=z_disk_dtype)
                    for k, v in train_shifted_z.items()
                },
            }
            if train_clean_self is not None:
                disk_payload["train_clean_self"] = train_clean_self.to(
                    dtype=z_disk_dtype
                )
            if val_clean_self is not None:
                disk_payload["val_clean_self"] = val_clean_self.to(
                    dtype=z_disk_dtype
                )
            if train_shifted_self:
                disk_payload["train_shifted_self"] = {
                    float(k): v.to(dtype=z_disk_dtype)
                    for k, v in train_shifted_self.items()
                }
            torch.save(disk_payload, tmp_file)
            os.replace(tmp_file, cache_file)
        except Exception:
            pass

    elapsed = time.perf_counter() - t0
    return _finalize_gpu_preextracted_bundle(
        model,
        train_ds,
        val_ds,
        train_clean_z,
        train_shifted_z,
        val_clean_z,
        device,
        cache_file=cache_file,
        loaded_from_disk=False,
        elapsed=elapsed,
        feature_dtype=feature_dtype,
        train_clean_self=train_clean_self,
        train_shifted_self=train_shifted_self,
        val_clean_self=val_clean_self,
        session_calibrated=need_sess_cal,
        train_meta=train_meta,
        val_meta=val_meta,
    )


def preextract_frozen_cnn_features(
    model,
    train_ds,
    val_ds,
    *,
    dataset: str,
    subset_tag: str,
    word_ckpt_sha256: str,
    window_seconds: float,
    window_start_offset_seconds: float = 0.0,
    shift_seconds: Iterable[float] = (),
    shift_mode: str = "deterministic_circular",
    preroll_seconds: float = 45.0,
    device: torch.device,
    batch_size: int = 512,
    amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    cache_to_disk: bool = True,
    show_progress: bool = True,
) -> dict:
    """一次性提取（或从本地缓存秒级加载）训练集 Clean + Shifted 与验证集 Clean 的冻结 Stage-1 CNN 特征。"""
    shifts = [float(s) for s in shift_seconds]
    norm_shift_mode = _normalize_shift_mode(shift_mode) or "deterministic_circular"
    eff_preroll = float(preroll_seconds)
    eff_baseline = float(getattr(train_ds, "baseline_seconds", 0.5))
    eff_causal_hp = float(getattr(train_ds, "causal_highpass_seconds", 0.0))
    eff_hp_mode = str(
        getattr(train_ds, "causal_highpass_mode", "moving_average") or "moving_average"
    ).strip().lower()
    eff_hp_hz = float(getattr(train_ds, "causal_highpass_hz", 0.5))
    eff_hp_order = int(getattr(train_ds, "causal_highpass_order", 2))
    eff_clamp = float(getattr(train_ds, "clamp", getattr(train_ds, "_clamp", 5.0)))
    amp_dtype = resolve_amp_dtype(amp_dtype)
    if bool(amp) and device.type == "cuda" and amp_dtype == torch.bfloat16:
        feature_dtype = torch.bfloat16
    elif bool(amp) and device.type == "cuda" and amp_dtype == torch.float16:
        feature_dtype = torch.float16
    else:
        feature_dtype = torch.float32
    z_disk_dtype = (
        torch.float16
        if (bool(amp) and device.type == "cuda" and amp_dtype == torch.float16)
        else torch.bfloat16
    )
    ctx_mod = getattr(model, "context_transformer", None)
    if ctx_mod is not None and (
        bool(getattr(ctx_mod, "uses_pre_head_features", False))
        or bool(getattr(ctx_mod, "session_calibration_enabled", False))
    ):
        return _preextract_with_prehead_or_session_calibration(
            model,
            train_ds,
            val_ds,
            dataset=dataset,
            subset_tag=subset_tag,
            word_ckpt_sha256=word_ckpt_sha256,
            window_seconds=window_seconds,
            window_start_offset_seconds=window_start_offset_seconds,
            shifts=shifts,
            norm_shift_mode=norm_shift_mode,
            eff_preroll=eff_preroll,
            eff_baseline=eff_baseline,
            eff_causal_hp=eff_causal_hp,
            eff_hp_mode=eff_hp_mode,
            eff_hp_hz=eff_hp_hz,
            eff_hp_order=eff_hp_order,
            eff_clamp=eff_clamp,
            device=device,
            batch_size=batch_size,
            amp=amp,
            amp_dtype=amp_dtype,
            feature_dtype=feature_dtype,
            cache_to_disk=cache_to_disk,
            show_progress=show_progress,
        )
    cache_file: Path | None = None
    if cache_to_disk and word_ckpt_sha256:
        cache_file = _preextracted_cache_path(
            dataset=dataset,
            subset_tag=subset_tag,
            word_ckpt_sha256=word_ckpt_sha256,
            window_seconds=window_seconds,
            window_start_offset_seconds=window_start_offset_seconds,
            shift_seconds=shifts,
            train_len=len(train_ds),
            val_len=len(val_ds),
            shift_mode=norm_shift_mode,
            preroll_seconds=eff_preroll,
            baseline_seconds=eff_baseline,
            causal_highpass_seconds=eff_causal_hp,
            causal_highpass_mode=eff_hp_mode,
            causal_highpass_hz=eff_hp_hz,
            causal_highpass_order=eff_hp_order,
            clamp=eff_clamp,
        )
        if cache_file.is_file():
            t0 = time.perf_counter()
            try:
                saved = _load_preextracted_pt(cache_file)
                if (
                    isinstance(saved, dict)
                    and saved.get("train_clean_z") is not None
                    and len(saved["train_clean_z"]) == len(train_ds)
                    and len(saved["val_clean_z"]) == len(val_ds)
                ):
                    elapsed = time.perf_counter() - t0
                    t_clean = saved.pop("train_clean_z")
                    t_shifted = saved.pop("train_shifted_z", None) or {}
                    v_clean = saved.pop("val_clean_z")
                    saved.clear()
                    del saved
                    return _finalize_gpu_preextracted_bundle(
                        model,
                        train_ds,
                        val_ds,
                        t_clean,
                        t_shifted,
                        v_clean,
                        device,
                        cache_file=cache_file,
                        loaded_from_disk=True,
                        elapsed=elapsed,
                        feature_dtype=feature_dtype,
                    )
            except Exception:
                pass

    t0 = time.perf_counter()
    donor_train_clean: torch.Tensor | None = None
    donor_val_clean: torch.Tensor | None = None
    donor_shifted: dict[float, torch.Tensor] = {}
    if cache_to_disk and word_ckpt_sha256:
        donor_candidates = [
            (
                _preextracted_cache_path(
                    dataset=dataset,
                    subset_tag=subset_tag,
                    word_ckpt_sha256=word_ckpt_sha256,
                    window_seconds=window_seconds,
                    window_start_offset_seconds=window_start_offset_seconds,
                    shift_seconds=list(DEFAULT_CAUSAL_PREROLL_SHIFT_SECONDS),
                    train_len=len(train_ds),
                    val_len=len(val_ds),
                    shift_mode=norm_shift_mode,
                    preroll_seconds=eff_preroll,
                    baseline_seconds=eff_baseline,
                    causal_highpass_seconds=eff_causal_hp,
                    causal_highpass_mode=eff_hp_mode,
                    causal_highpass_hz=eff_hp_hz,
                    causal_highpass_order=eff_hp_order,
                    clamp=eff_clamp,
                ),
                norm_shift_mode,
            ),
            (
                _preextracted_cache_path(
                    dataset=dataset,
                    subset_tag=subset_tag,
                    word_ckpt_sha256=word_ckpt_sha256,
                    window_seconds=window_seconds,
                    window_start_offset_seconds=window_start_offset_seconds,
                    shift_seconds=list(DEFAULT_SIAMESE_SHIFT_SECONDS),
                    train_len=len(train_ds),
                    val_len=len(val_ds),
                    shift_mode="deterministic_circular",
                    baseline_seconds=eff_baseline,
                    causal_highpass_seconds=eff_causal_hp,
                    causal_highpass_mode=eff_hp_mode,
                    causal_highpass_hz=eff_hp_hz,
                    causal_highpass_order=eff_hp_order,
                    clamp=eff_clamp,
                ),
                "deterministic_circular",
            ),
            (
                _preextracted_cache_path(
                    dataset=dataset,
                    subset_tag=subset_tag,
                    word_ckpt_sha256=word_ckpt_sha256,
                    window_seconds=window_seconds,
                    window_start_offset_seconds=window_start_offset_seconds,
                    shift_seconds=[],
                    train_len=len(train_ds),
                    val_len=len(val_ds),
                    shift_mode="deterministic_circular",
                    baseline_seconds=eff_baseline,
                    causal_highpass_seconds=eff_causal_hp,
                    causal_highpass_mode=eff_hp_mode,
                    causal_highpass_hz=eff_hp_hz,
                    causal_highpass_order=eff_hp_order,
                    clamp=eff_clamp,
                ),
                "deterministic_circular",
            ),
        ]
        for donor_path, donor_mode in donor_candidates:
            if cache_file is not None and donor_path == cache_file:
                continue
            if not donor_path.is_file():
                continue
            try:
                donor = _load_preextracted_pt(donor_path)
                if (
                    isinstance(donor, dict)
                    and donor.get("train_clean_z") is not None
                    and len(donor["train_clean_z"]) == len(train_ds)
                    and len(donor["val_clean_z"]) == len(val_ds)
                ):
                    if donor_train_clean is None:
                        donor_train_clean = donor["train_clean_z"]
                        donor_val_clean = donor["val_clean_z"]
                    if donor_mode == norm_shift_mode and isinstance(
                        donor.get("train_shifted_z"), dict
                    ):
                        for sk, sv in donor["train_shifted_z"].items():
                            if len(sv) == len(train_ds) and float(sk) not in donor_shifted:
                                donor_shifted[float(sk)] = sv
            except Exception:
                continue

    print(
        f" [Pre-Extract Cache] Pre-extracting frozen Stage-1 CNN features "
        f"(Clean 0s + {len(shifts)} shifted conditions [{norm_shift_mode}], window={window_seconds:.2f}s)...",
        flush=True,
    )
    need_clean = not (donor_train_clean is not None and donor_val_clean is not None)
    missing_train_shifts = [float(s) for s in shifts if float(s) not in donor_shifted]
    train_shifted_cpu: dict[float, torch.Tensor] = {}
    train_clean_cpu: torch.Tensor | None = None
    val_clean_cpu: torch.Tensor | None = None

    if not need_clean:
        train_clean_cpu = donor_train_clean
        val_clean_cpu = donor_val_clean
        print(
            " [Pre-Extract Cache] Reused Clean 0s (Train & Val) from matching Stage-1 cache.",
            flush=True,
        )

    batch_train_shifts = ([0.0] if need_clean else []) + missing_train_shifts
    tmp_mmap_dir = tempfile.TemporaryDirectory(prefix="braindecoding_preextract_")
    try:
        if len(batch_train_shifts) >= 1 and _can_use_recording_grouped_fast_extract(train_ds):
            # 单遍按录音读盘并在 GPU 端切取 Clean 0s + 全部错位条件；大张量自动落盘 memmap 防 12GB RAM OOM
            z_multi_map, _, _ = _extract_word_window_dataset_multi_shift_fast(
                model,
                train_ds,
                shifts=batch_train_shifts,
                device=device,
                batch_size=batch_size,
                amp=amp,
                amp_dtype=amp_dtype,
                shift_mode=norm_shift_mode,
                preroll_seconds=eff_preroll,
                show_progress=show_progress,
                progress_desc=(
                    "Pre-extract [Train | Clean 0s]"
                    if (need_clean and not missing_train_shifts)
                    else (
                        f"Pre-extract [Train | Clean+{len(missing_train_shifts)} shifts ({norm_shift_mode})]"
                        if need_clean
                        else f"Pre-extract [Train | {len(missing_train_shifts)} shifts ({norm_shift_mode})]"
                    )
                ),
                store_dtype=z_disk_dtype,
                memmap_dir=Path(tmp_mmap_dir.name),
            )
            if need_clean:
                train_clean_cpu = z_multi_map.pop(0.0)
                val_clean_cpu = _extract_single_dataset_cnn_embeddings(
                    model,
                    val_ds,
                    device=device,
                    batch_size=batch_size,
                    amp=amp,
                    amp_dtype=amp_dtype,
                    temporal_shift_seconds=0.0,
                    shift_mode=norm_shift_mode,
                    preroll_seconds=eff_preroll,
                    show_progress=show_progress,
                    progress_desc="Pre-extract [Val   | Clean 0s]",
                )
            for shift_sec in shifts:
                f_sec = float(shift_sec)
                if f_sec in donor_shifted:
                    train_shifted_cpu[f_sec] = donor_shifted.pop(f_sec)
                else:
                    train_shifted_cpu[f_sec] = z_multi_map.pop(f_sec)
        else:
            if need_clean:
                train_clean_cpu = _extract_single_dataset_cnn_embeddings(
                    model,
                    train_ds,
                    device=device,
                    batch_size=batch_size,
                    amp=amp,
                    amp_dtype=amp_dtype,
                    temporal_shift_seconds=0.0,
                    shift_mode=norm_shift_mode,
                    preroll_seconds=eff_preroll,
                    show_progress=show_progress,
                    progress_desc="Pre-extract [Train | Clean 0s]",
                )
                val_clean_cpu = _extract_single_dataset_cnn_embeddings(
                    model,
                    val_ds,
                    device=device,
                    batch_size=batch_size,
                    amp=amp,
                    amp_dtype=amp_dtype,
                    temporal_shift_seconds=0.0,
                    shift_mode=norm_shift_mode,
                    preroll_seconds=eff_preroll,
                    show_progress=show_progress,
                    progress_desc="Pre-extract [Val   | Clean 0s]",
                )
            for shift_sec in shifts:
                f_sec = float(shift_sec)
                if f_sec in donor_shifted:
                    train_shifted_cpu[f_sec] = donor_shifted.pop(f_sec)
                    continue
                shift_label = f"{shift_sec:+.0f}s" if abs(shift_sec - round(shift_sec)) < 1e-6 else f"{shift_sec:+.1f}s"
                train_shifted_cpu[f_sec] = _extract_single_dataset_cnn_embeddings(
                    model,
                    train_ds,
                    device=device,
                    batch_size=batch_size,
                    amp=amp,
                    amp_dtype=amp_dtype,
                    temporal_shift_seconds=f_sec,
                    shift_mode=norm_shift_mode,
                    preroll_seconds=eff_preroll,
                    show_progress=show_progress,
                    progress_desc=f"Pre-extract [Train | Shift {shift_label} ({norm_shift_mode})]",
                )
        donor_shifted.clear()
        assert train_clean_cpu is not None and val_clean_cpu is not None

        if cache_file is not None:
            try:
                tmp_file = cache_file.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "word_ckpt_sha256": str(word_ckpt_sha256),
                        "shift_mode": norm_shift_mode,
                        "preroll_seconds": eff_preroll,
                        "train_clean_z": _as_disk_dtype_no_copy(train_clean_cpu, z_disk_dtype),
                        "val_clean_z": _as_disk_dtype_no_copy(val_clean_cpu, z_disk_dtype),
                        "train_shifted_z": {
                            float(k): _as_disk_dtype_no_copy(v, z_disk_dtype)
                            for k, v in train_shifted_cpu.items()
                        },
                    },
                    tmp_file,
                )
                os.replace(tmp_file, cache_file)
            except Exception:
                pass

        elapsed = time.perf_counter() - t0
        bundle = _finalize_gpu_preextracted_bundle(
            model,
            train_ds,
            val_ds,
            train_clean_cpu,
            train_shifted_cpu,
            val_clean_cpu,
            device,
            cache_file=cache_file,
            loaded_from_disk=False,
            elapsed=elapsed,
            feature_dtype=feature_dtype,
        )
        return bundle
    finally:
        train_clean_cpu = None
        val_clean_cpu = None
        train_shifted_cpu.clear()
        gc.collect()
        tmp_mmap_dir.cleanup()


def refresh_preextracted_train_features(
    preextracted_cache: dict,
    model,
    train_ds,
    *,
    shift_seconds: Iterable[float] = (),
    shift_mode: str = "preroll",
    preroll_seconds: float = 45.0,
    device: torch.device,
    batch_size: int = 512,
    amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    show_progress: bool = False,
) -> dict:
    """在每轮刷新合成平滑脉冲流后，原地更新 GPU 驻留的训练集 Clean/Shifted 冻结 CNN 特征（不重提 Val）。"""
    shifts = [float(s) for s in shift_seconds]
    norm_shift_mode = _normalize_shift_mode(shift_mode) or "preroll"
    eff_preroll = float(preroll_seconds)
    ctx_mod = getattr(model, "context_transformer", None)
    need_pre_head = bool(
        ctx_mod is not None and getattr(ctx_mod, "uses_pre_head_features", False)
    )
    need_sess_cal = bool(
        ctx_mod is not None and getattr(ctx_mod, "session_calibration_enabled", False)
    )
    if need_pre_head or need_sess_cal:
        bins_only = bool(
            need_pre_head and getattr(ctx_mod, "bins_only_extra_features", False)
        )
        need_h_pre = bool(need_pre_head and not bins_only)
        need_bins_pca = bool(
            need_pre_head and getattr(ctx_mod, "use_h_bins_pca", False)
        )
        t_meta = preextracted_cache["train_meta"]
        z_raw, h_pre_raw, h_bins_proj = _extract_single_dataset_stage1_features(
            model,
            train_ds,
            device=device,
            batch_size=batch_size,
            amp=amp,
            amp_dtype=amp_dtype,
            temporal_shift_seconds=0.0,
            shift_mode=norm_shift_mode,
            preroll_seconds=eff_preroll,
            show_progress=show_progress,
            progress_desc="Refresh [Train | Clean 0s + PreHead]",
            return_pre_head=need_h_pre,
            return_raw_h_bins=False,
            project_h_bins_fn=(ctx_mod.project_h_bins if need_bins_pca else None),
        )
        z_cal, self_cal = ctx_mod.calibrate_stage1_features(
            z_raw,
            h_pre_raw,
            h_bins_proj,
            recording_ids=t_meta["recording_ids"],
            subject_indices=t_meta["subject_indices"],
            onset_seconds=t_meta["onset_seconds"],
        )
        preextracted_cache["train_clean_z_pad"][: len(train_ds)].copy_(
            z_cal, non_blocking=False
        )
        if (
            self_cal is not None
            and preextracted_cache.get("train_clean_self_pad") is not None
        ):
            preextracted_cache["train_clean_self_pad"][: len(train_ds)].copy_(
                self_cal, non_blocking=False
            )
        for f_sec in shifts:
            sh_z_raw, sh_h_pre_raw, sh_h_bins_proj = (
                _extract_single_dataset_stage1_features(
                    model,
                    train_ds,
                    device=device,
                    batch_size=batch_size,
                    amp=amp,
                    amp_dtype=amp_dtype,
                    temporal_shift_seconds=f_sec,
                    shift_mode=norm_shift_mode,
                    preroll_seconds=eff_preroll,
                    show_progress=show_progress,
                    progress_desc=f"Refresh [Train | Shift {f_sec:+.0f}s + PreHead]",
                    return_pre_head=need_h_pre,
                    return_raw_h_bins=False,
                    project_h_bins_fn=(
                        ctx_mod.project_h_bins if need_bins_pca else None
                    ),
                )
            )
            sh_z_cal, sh_self_cal = ctx_mod.calibrate_stage1_features(
                sh_z_raw,
                sh_h_pre_raw,
                sh_h_bins_proj,
                recording_ids=t_meta["recording_ids"],
                subject_indices=t_meta["subject_indices"],
                onset_seconds=t_meta["onset_seconds"],
            )
            if f_sec in preextracted_cache["train_shifted_z_pad"]:
                preextracted_cache["train_shifted_z_pad"][f_sec][
                    : len(train_ds)
                ].copy_(sh_z_cal, non_blocking=False)
            else:
                unpad, pad = _alloc_padded_gpu_feature_matrix(
                    sh_z_cal,
                    device,
                    dtype=preextracted_cache["train_clean_z_pad"].dtype,
                )
                preextracted_cache["train_shifted_z"][f_sec] = unpad
                preextracted_cache["train_shifted_z_pad"][f_sec] = pad
            if sh_self_cal is not None:
                self_sh_pad = preextracted_cache.setdefault(
                    "train_shifted_self_pad", {}
                )
                self_sh_unpad = preextracted_cache.setdefault(
                    "train_shifted_self", {}
                )
                if f_sec in self_sh_pad:
                    self_sh_pad[f_sec][: len(train_ds)].copy_(
                        sh_self_cal, non_blocking=False
                    )
                else:
                    s_unpad, s_pad = _alloc_padded_gpu_feature_matrix(
                        sh_self_cal,
                        device,
                        dtype=preextracted_cache["train_clean_z_pad"].dtype,
                    )
                    self_sh_unpad[f_sec] = s_unpad
                    self_sh_pad[f_sec] = s_pad
        return preextracted_cache

    clean_dst = preextracted_cache["train_clean_z_pad"][: len(train_ds)]
    _extract_single_dataset_cnn_embeddings(
        model,
        train_ds,
        device=device,
        batch_size=batch_size,
        amp=amp,
        amp_dtype=amp_dtype,
        temporal_shift_seconds=0.0,
        shift_mode=norm_shift_mode,
        preroll_seconds=eff_preroll,
        show_progress=show_progress,
        progress_desc="Refresh [Train | Clean 0s]",
        out_tensor=clean_dst,
    )

    for f_sec in shifts:
        if f_sec in preextracted_cache["train_shifted_z_pad"]:
            shift_dst = preextracted_cache["train_shifted_z_pad"][f_sec][
                : len(train_ds)
            ]
            _extract_single_dataset_cnn_embeddings(
                model,
                train_ds,
                device=device,
                batch_size=batch_size,
                amp=amp,
                amp_dtype=amp_dtype,
                temporal_shift_seconds=f_sec,
                shift_mode=norm_shift_mode,
                preroll_seconds=eff_preroll,
                show_progress=show_progress,
                progress_desc=f"Refresh [Train | Shift {f_sec:+.0f}s]",
                out_tensor=shift_dst,
            )
        else:
            shifted_cpu = _extract_single_dataset_cnn_embeddings(
                model,
                train_ds,
                device=device,
                batch_size=batch_size,
                amp=amp,
                amp_dtype=amp_dtype,
                temporal_shift_seconds=f_sec,
                shift_mode=norm_shift_mode,
                preroll_seconds=eff_preroll,
                show_progress=show_progress,
                progress_desc=f"Refresh [Train | Shift {f_sec:+.0f}s]",
            )
            unpad, pad = _alloc_padded_gpu_feature_matrix(
                shifted_cpu,
                device,
                dtype=preextracted_cache["train_clean_z_pad"].dtype,
            )
            preextracted_cache["train_shifted_z"][f_sec] = unpad
            preextracted_cache["train_shifted_z_pad"][f_sec] = pad
    return preextracted_cache
