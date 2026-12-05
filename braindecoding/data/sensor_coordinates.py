"""跨数据集复用的传感器布局工具。"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Sequence

import numpy as np


BIOSEMI128_CHANNEL_NAMES: tuple[str, ...] = tuple(
    f"{letter}{index}" for letter in "ABCD" for index in range(1, 33)
)

LPPHK_NEUROSCAN60_CHANNEL_NAMES: tuple[str, ...] = (
    "FP1", "FPZ", "FP2", "AF3", "AF4",
    "F11", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "F12",
    "FT11", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT12",
    "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POZ", "PO4", "PO8",
    "O1", "OZ", "O2",
)

LPPHK_NEUROSCAN60_1005_ALIAS: dict[str, str] = {
    "F11": "F9",
    "F12": "F10",
    "FT11": "FT9",
    "FT12": "FT10",
}


def vectorview_channel_positions(channel_names, layout_path=None) -> np.ndarray:
    """从 MNE 内置布局文件中解析 Neuromag Vectorview 通道位置。"""
    if layout_path is None:
        spec = importlib.util.find_spec("mne")
        if spec is None or spec.origin is None:
            raise ImportError(
                "需要安装 mne，或在配置中提供 Vectorview-all.lout 的 layout_path。"
            )
        layout_path = (
            Path(spec.origin).parent
            / "channels"
            / "data"
            / "layouts"
            / "Vectorview-all.lout"
        )
    layout_path = Path(layout_path)
    if not layout_path.exists():
        raise FileNotFoundError(f"找不到 Vectorview layout：{layout_path}")
    positions = {}
    lines = layout_path.read_text(encoding="utf-8").splitlines()[1:]
    for line in lines:
        fields = line.split()
        if len(fields) < 7:
            continue
        name = "".join(fields[5:])
        positions[name] = (float(fields[1]), float(fields[2]))
    try:
        output = np.asarray(
            [positions[str(name).replace(" ", "")] for name in channel_names],
            dtype=np.float32,
        )
    except KeyError as exc:
        raise KeyError(f"Vectorview layout 缺少通道 {exc.args[0]}。") from exc
    lower = output.min(axis=0, keepdims=True)
    span = output.max(axis=0, keepdims=True) - lower
    output = (output - lower) / np.maximum(span, 1e-8)
    return output.astype(np.float32)


def biosemi128_channel_positions(
    channel_names: Sequence[str] = BIOSEMI128_CHANNEL_NAMES,
) -> np.ndarray:
    """从 MNE 标准 biosemi128 头皮布局解析 128 导联 EEG 归一化二维位置（对齐 d'Ascoli ChannelPositions）。"""
    names = [str(name).strip() for name in channel_names]
    known = set(BIOSEMI128_CHANNEL_NAMES)
    unknown = [name for name in names if name not in known]
    if unknown:
        raise KeyError(f"BioSemi128 montage 缺少通道 {unknown[0]}。")
    try:
        import mne
    except ImportError as exc:
        raise ImportError("解析 BioSemi128 传感器坐标需要安装 mne。") from exc

    montage = mne.channels.make_standard_montage("biosemi128")
    info = mne.create_info(names, sfreq=128.0, ch_types="eeg")
    info.set_montage(montage)
    layout = mne.find_layout(info)
    pos_by_name = {
        str(name).strip(): (float(layout.pos[idx, 0]), float(layout.pos[idx, 1]))
        for idx, name in enumerate(layout.names)
    }
    try:
        coords = np.asarray([pos_by_name[name] for name in names], dtype=np.float32)
    except KeyError as exc:
        raise KeyError(f"BioSemi128 layout 缺少通道 {exc.args[0]}。") from exc
    if coords.shape != (len(names), 2) or not np.isfinite(coords).all():
        raise ValueError(f"BioSemi128 传感器坐标无效：{coords.shape}")
    lower = coords.min(axis=0, keepdims=True)
    span = coords.max(axis=0, keepdims=True) - lower
    return ((coords - lower) / np.maximum(span, 1e-8)).astype(np.float32)


def lpphk_neuroscan60_channel_positions(
    channel_names: Sequence[str] = LPPHK_NEUROSCAN60_CHANNEL_NAMES,
) -> np.ndarray:
    """从 MNE 10-05 头皮蒙太奇解析 LPPHK Neuroscan 60 导联 EEG 归一化二维位置。"""
    names = [str(name).strip() for name in channel_names]
    known = set(LPPHK_NEUROSCAN60_CHANNEL_NAMES)
    upper_names = [name.upper() for name in names]
    unknown = [raw for raw, up in zip(names, upper_names) if up not in known]
    if unknown:
        raise KeyError(f"LPPHK Neuroscan60 montage 缺少通道 {unknown[0]}。")
    try:
        import mne
    except ImportError as exc:
        raise ImportError("解析 LPPHK Neuroscan60 传感器坐标需要安装 mne。") from exc

    montage = None
    for montage_name in ("colin27_1005", "standard_1005"):
        try:
            montage = mne.channels.make_standard_montage(montage_name)
            break
        except ValueError:
            continue
    if montage is None:
        raise RuntimeError("当前 MNE 环境缺少 colin27_1005 / standard_1005 蒙太奇。")

    mont_pos = {
        str(key).upper(): np.asarray(val, dtype=np.float64)
        for key, val in montage.get_positions()["ch_pos"].items()
    }
    mapped_pos: dict[str, np.ndarray] = {}
    for raw_name, upper_name in zip(names, upper_names):
        alias = LPPHK_NEUROSCAN60_1005_ALIAS.get(upper_name, upper_name)
        if alias not in mont_pos:
            raise KeyError(f"10-05 montage 缺少 LPPHK 通道 {raw_name} ({alias})。")
        mapped_pos[raw_name] = mont_pos[alias]

    dig_montage = mne.channels.make_dig_montage(ch_pos=mapped_pos, coord_frame="head")
    info = mne.create_info(names, sfreq=1000.0, ch_types="eeg")
    info.set_montage(dig_montage)
    layout = mne.find_layout(info)
    pos_by_name = {
        str(name).strip(): (float(layout.pos[idx, 0]), float(layout.pos[idx, 1]))
        for idx, name in enumerate(layout.names)
    }
    try:
        coords = np.asarray([pos_by_name[name] for name in names], dtype=np.float32)
    except KeyError as exc:
        raise KeyError(f"LPPHK Neuroscan60 layout 缺少通道 {exc.args[0]}。") from exc
    if coords.shape != (len(names), 2) or not np.isfinite(coords).all():
        raise ValueError(f"LPPHK Neuroscan60 传感器坐标无效：{coords.shape}")
    lower = coords.min(axis=0, keepdims=True)
    span = coords.max(axis=0, keepdims=True) - lower
    return ((coords - lower) / np.maximum(span, 1e-8)).astype(np.float32)
