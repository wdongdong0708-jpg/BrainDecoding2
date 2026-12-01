"""Stage-2 逐次递进改进阶梯（R0–R4b + R3b + 流式 r=2）单元测试与防泄漏校验。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from braindecoding.config import PROJECT_ROOT, load_yaml_with_extends
from braindecoding.data.word_window_dataset import (
    RUNTIME_CONTEXT_COLUMN,
    add_recording_chunk_context_uid,
)
from braindecoding.losses import build_siglip_loss
from braindecoding.models import (
    SalienceGatedAdditiveV2Encoder,
    SignedFirLruAdditiveEncoder,
    build_brain_embedding_model,
    build_context_encoder,
)
from braindecoding.models.fir_lru_context_encoder import _complex_diagonal_lru_scan
from braindecoding.optimizers import build_adamw_for_modules
from braindecoding.training.donor_splicing_augmentation import (
    TrainTimeDonorSplicer,
    resolve_donor_splicing_config,
)
from braindecoding.training.siamese_debiased_training import (
    train_one_epoch_siamese_debiased,
)


def _naive_lru_reference(
    u_re: torch.Tensor,
    u_im: torch.Tensor,
    r: torch.Tensor,
    theta: torch.Tensor,
    *,
    delay: int,
    reverse: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """逐步 Python 复数递推参考实现，用于逐位核验块向量化扫描精确等价。"""
    bsz, seq_len, state_dim = u_re.shape
    lam_re = r * torch.cos(theta)
    lam_im = r * torch.sin(theta)
    h_re = torch.zeros_like(u_re)
    h_im = torch.zeros_like(u_im)
    if not reverse:
        cur_re = torch.zeros((bsz, state_dim), dtype=u_re.dtype)
        cur_im = torch.zeros((bsz, state_dim), dtype=u_im.dtype)
        for t in range(seq_len):
            nxt_re = cur_re * lam_re - cur_im * lam_im + u_re[:, t, :]
            nxt_im = cur_re * lam_im + cur_im * lam_re + u_im[:, t, :]
            h_re[:, t, :] = nxt_re
            h_im[:, t, :] = nxt_im
            cur_re, cur_im = nxt_re, nxt_im
        out_re = torch.zeros_like(h_re)
        out_im = torch.zeros_like(h_im)
        if seq_len > delay:
            out_re[:, delay:, :] = h_re[:, :-delay, :]
            out_im[:, delay:, :] = h_im[:, :-delay, :]
        return out_re, out_im

    cur_re = torch.zeros((bsz, state_dim), dtype=u_re.dtype)
    cur_im = torch.zeros((bsz, state_dim), dtype=u_im.dtype)
    for t in range(seq_len - 1, -1, -1):
        nxt_re = cur_re * lam_re - cur_im * lam_im + u_re[:, t, :]
        nxt_im = cur_re * lam_im + cur_im * lam_re + u_im[:, t, :]
        h_re[:, t, :] = nxt_re
        h_im[:, t, :] = nxt_im
        cur_re, cur_im = nxt_re, nxt_im
    out_re = torch.zeros_like(h_re)
    out_im = torch.zeros_like(h_im)
    if seq_len > delay:
        out_re[:, :-delay, :] = h_re[:, delay:, :]
        out_im[:, :-delay, :] = h_im[:, delay:, :]
    return out_re, out_im


@pytest.mark.parametrize("seq_len", [17, 64, 185])
@pytest.mark.parametrize("reverse", [False, True])
def test_complex_diagonal_lru_scan_matches_naive_recurrence(seq_len: int, reverse: bool):
    torch.manual_seed(42)
    bsz, state_dim = 3, 24
    u_re = torch.randn(bsz, seq_len, state_dim, dtype=torch.float32)
    u_im = torch.randn(bsz, seq_len, state_dim, dtype=torch.float32)
    # 模拟右侧变长填充位清零
    if seq_len >= 10:
        u_re[1, seq_len - 5 :, :] = 0.0
        u_im[1, seq_len - 5 :, :] = 0.0
    r = torch.linspace(0.60, 0.96, state_dim, dtype=torch.float32)
    theta = torch.linspace(0.0, 0.78, state_dim, dtype=torch.float32)

    fast_re, fast_im = _complex_diagonal_lru_scan(
        u_re, u_im, r, theta, delay=4, reverse=reverse, chunk_size=64
    )
    ref_re, ref_im = _naive_lru_reference(
        u_re, u_im, r, theta, delay=4, reverse=reverse
    )
    assert torch.allclose(fast_re, ref_re, atol=1e-5, rtol=1e-5)
    assert torch.allclose(fast_im, ref_im, atol=1e-5, rtol=1e-5)

    # 后向 LRU 对右侧零填充长度严格不变
    if reverse and seq_len == 17:
        pad_extra = torch.zeros(bsz, 13, state_dim, dtype=torch.float32)
        ext_re, ext_im = _complex_diagonal_lru_scan(
            torch.cat([u_re, pad_extra], dim=1),
            torch.cat([u_im, pad_extra], dim=1),
            r,
            theta,
            delay=4,
            reverse=True,
            chunk_size=64,
        )
        assert torch.allclose(ext_re[:, :seq_len, :], fast_re, atol=1e-6)
        assert torch.allclose(ext_im[:, :seq_len, :], fast_im, atol=1e-6)


def test_signed_fir_lru_forward_equivalence_cone_axis_and_gradients():
    torch.manual_seed(7)
    dim = 64
    enc = build_context_encoder(
        dim,
        {
            "architecture": "signed_fir_lru_additive",
            "heads": 4,
            "head_dimension": 8,
            "fir_left_radius": 3,
            "fir_right_radius": 3,
            "lru_state_dim": 16,
            "bidirectional_lru": True,
            "residual_max_norm": 0.65,
            "attention_dropout": 0.0,
            "session_calibration": {"enabled": True, "shrinkage_m0": 50.0, "lag_gap": 2},
        },
    )
    assert isinstance(enc, SignedFirLruAdditiveEncoder)
    mu0 = F.normalize(torch.randn(dim), dim=-1)
    u0 = F.normalize(torch.randn(dim), dim=-1)
    enc.set_clean_input_mean(mu0)
    enc.set_text_cone_axis(u0)
    enc.eval()

    g0 = F.normalize(torch.randn(10, dim), dim=-1)
    g1 = F.normalize(torch.randn(6, dim), dim=-1)
    feats = torch.cat([g0, g1], dim=0)
    gids = torch.tensor([0] * 10 + [1] * 6, dtype=torch.long)

    out_fwd = enc(feats, gids)

    padded = torch.zeros(2, 14, dim)
    padded[0, :10] = g0
    padded[1, :6] = g1
    mask = torch.zeros(2, 14, dtype=torch.bool)
    mask[0, :10] = True
    mask[1, :6] = True
    out_pad = enc.forward_padded(padded, mask, num_branches=1, synchronize_dropout_rng=False)

    assert torch.allclose(out_fwd[:10], out_pad[0, :10], atol=1e-5)
    assert torch.allclose(out_fwd[10:], out_pad[1, :6], atol=1e-5)

    # 校验单目标查询 target_col_idx 与全序列逐位一致
    t_groups = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    t_cols = torch.tensor([0, 5, 2, 5], dtype=torch.long)
    out_q = enc.forward_padded(
        padded,
        mask,
        target_group_idx=t_groups,
        target_col_idx=t_cols,
        num_branches=1,
        synchronize_dropout_rng=False,
    )
    for qi in range(len(t_cols)):
        assert torch.allclose(out_q[qi], out_pad[t_groups[qi], t_cols[qi]], atol=1e-5)

    # 校验独立文本锥轴投影 c_i = z_i^T u_0 严格守恒
    c_in = (feats * u0.unsqueeze(0)).sum(dim=-1)
    c_out = (out_fwd * u0.unsqueeze(0)).sum(dim=-1)
    assert torch.allclose(c_in, c_out, atol=1e-4)

    # 校验所有关键参数（含 FIR 正负核与前/后向 LRU 极点）均有有限非零梯度
    enc.train()
    out_tr = enc.forward_padded(padded, mask, num_branches=1, synchronize_dropout_rng=False)
    loss = (out_tr * torch.randn_like(out_tr)).sum()
    loss.backward()
    for pname in (
        "gate_proj.weight",
        "value_proj.weight",
        "pos_logits",
        "neg_logits",
        "sink_logits",
        "out_proj.weight",
        "lru_fwd_nu_log",
        "lru_fwd_theta",
        "lru_fwd_b_re.weight",
        "lru_fwd_c_re.weight",
        "lru_bwd_nu_log",
        "lru_bwd_theta",
        "lru_bwd_b_im.weight",
        "lru_bwd_c_im.weight",
    ):
        param = dict(enc.named_parameters())[pname]
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert float(param.grad.abs().sum().item()) > 0.0

    # 解耦权重衰减必须豁免 FIR 核与 LRU 极点参数
    opt = build_adamw_for_modules(
        [enc],
        {"learning_rate": 3e-4, "weight_decay": 0.01, "decoupled_weight_decay": True},
    )
    no_decay_ids = {
        id(p) for grp in opt.param_groups if grp["weight_decay"] == 0.0 for p in grp["params"]
    }
    for pname in ("pos_logits", "neg_logits", "sink_logits", "lru_fwd_nu_log", "lru_fwd_theta", "lru_bwd_nu_log", "lru_bwd_theta"):
        assert id(dict(enc.named_parameters())[pname]) in no_decay_ids


def test_streaming_lookahead2_and_causal_zero_future_leakage():
    torch.manual_seed(11)
    dim = 48
    enc = SignedFirLruAdditiveEncoder(
        dim,
        {
            "heads": 4,
            "head_dimension": 8,
            "fir_left_radius": 3,
            "fir_right_radius": 2,
            "lru_state_dim": 16,
            "bidirectional_lru": False,
            "attention_dropout": 0.0,
        },
    )
    enc.set_clean_input_mean(torch.zeros(dim))
    enc.set_text_cone_axis(F.normalize(torch.ones(dim), dim=-1))
    enc.eval()

    x = F.normalize(torch.randn(1, 12, dim), dim=-1)
    mask = torch.ones(1, 12, dtype=torch.bool)
    y_base = enc.forward_padded(x, mask)

    # 扰动第 +3 词及之后（位置 7..11），位置 4（最多前瞻 r=2 到位置 6）输出必须完全不变
    x_fut = x.clone()
    x_fut[0, 7:, :] = F.normalize(torch.randn(5, dim), dim=-1)
    y_fut = enc.forward_padded(x_fut, mask)
    assert torch.allclose(y_base[0, :5], y_fut[0, :5], atol=1e-6)

    # causal_override=True 时扰动位置 5 及之后，位置 4 必须完全不变
    y_c_base = enc.forward_padded(x, mask, causal_override=True)
    x_c_fut = x.clone()
    x_c_fut[0, 5:, :] = F.normalize(torch.randn(7, dim), dim=-1)
    y_c_fut = enc.forward_padded(x_c_fut, mask, causal_override=True)
    assert torch.allclose(y_c_base[0, :5], y_c_fut[0, :5], atol=1e-6)


def test_v2_session_calibration_zero_state_dict_change_and_strict_causality():
    dim = 32
    v2_off = SalienceGatedAdditiveV2Encoder(
        dim, {"heads": 4, "head_dimension": 8, "session_calibration": {"enabled": False}}
    )
    v2_on = SalienceGatedAdditiveV2Encoder(
        dim,
        {
            "heads": 4,
            "head_dimension": 8,
            "session_calibration": {"enabled": True, "shrinkage_m0": 50.0, "lag_gap": 2},
        },
    )
    assert list(v2_off.state_dict().keys()) == list(v2_on.state_dict().keys())
    v2_on.set_clean_input_mean(torch.zeros(dim))

    torch.manual_seed(3)
    z = F.normalize(torch.randn(20, dim), dim=-1)
    rec_ids = ["sub-01_run-01"] * 20
    subjs = torch.zeros(20, dtype=torch.long)
    onsets = torch.arange(20, dtype=torch.float32) * 0.4

    z_cal_1, self_1 = v2_on.calibrate_stage1_features(
        z, recording_ids=rec_ids, subject_indices=subjs, onset_seconds=onsets
    )
    assert self_1 is None
    z_pert = z.clone()
    z_pert[10:] = F.normalize(torch.randn(10, dim), dim=-1)
    z_cal_2, _ = v2_on.calibrate_stage1_features(
        z_pert, recording_ids=rec_ids, subject_indices=subjs, onset_seconds=onsets
    )
    # 严格因果：修改第 10 词及之后绝不影响前 10 词校准结果
    assert torch.allclose(z_cal_1[:10], z_cal_2[:10], atol=1e-6)


def test_recording_chunk_context_uid_and_anti_leakage_guards():
    rows = []
    for i in range(150):
        rows.append(
            {
                "受试者": "sub-01",
                "记录编号": "sub-01_run-01",
                "上下文编号": f"sent-{i // 12}",
                "记录内序号": i,
                "数据划分": "train",
            }
        )
    df = pd.DataFrame(rows)
    chunked = add_recording_chunk_context_uid(
        df, chunk_words=64, split_policy="simpleb2t"
    )
    counts = chunked.groupby(RUNTIME_CONTEXT_COLUMN, sort=False).size().tolist()
    assert counts == [64, 64, 22]

    # 必须在 dascoli_sequence_hash 句级划分上硬拒绝
    with pytest.raises(ValueError, match="dascoli_sequence_hash"):
        add_recording_chunk_context_uid(
            df, chunk_words=64, split_policy="dascoli_sequence_hash"
        )

    # 必须在稀疏（句级切碎）事件表上硬拒绝（密度 15/150 = 0.10 < 0.50）
    sparse_df = df.iloc[::10].copy()
    with pytest.raises(ValueError, match="事件连续密度"):
        add_recording_chunk_context_uid(sparse_df, chunk_words=64)

    # 必须在混合多个数据划分时硬拒绝
    mixed_df = df.copy()
    mixed_df.loc[100:, "数据划分"] = "test"
    with pytest.raises(ValueError, match="单个数据划分"):
        add_recording_chunk_context_uid(mixed_df, chunk_words=64, split_policy="simpleb2t")


def test_train_time_donor_splicer_zero_overlap_and_end_to_end_step():
    # 构造 4 名被试 × 30 词的训练集，重复词表含唯一孤词测试安全保底
    vocab = ["le", "petit", "prince", "dit", "oui", "non"]
    words, rec_ids, subjs, onsets, sents = [], [], [], [], []
    for s_idx in range(4):
        for t in range(30):
            words.append("hapax_only_once" if (s_idx == 0 and t == 29) else vocab[t % len(vocab)])
            rec_ids.append(f"sub-{s_idx+1:02d}_run-01")
            subjs.append(s_idx)
            onsets.append(float(t) * 0.4)
            sents.append(s_idx * 3 + (t // 10))

    splicer = TrainTimeDonorSplicer(
        words=words,
        recording_ids=rec_ids,
        subject_indices=subjs,
        onset_seconds=onsets,
        group_probability=1.0,
        token_probability=1.0,
        min_gap_seconds=10.0,
        allow_cross_subject=True,
        neighbor_radius=2,
    )
    rng = np.random.default_rng(0)
    batch_idx = np.arange(len(words), dtype=np.int64)
    spliced_idx, n_rep, n_sel = splicer.splice_batch_indices(batch_idx, np.asarray(sents), rng)
    assert n_sel == len(words)
    assert n_rep > int(0.9 * len(words))
    # 孤词安全保留原位
    assert spliced_idx[29] == 29
    for pos in range(len(words)):
        d_i = int(spliced_idx[pos])
        assert words[d_i] == words[pos]
        if d_i != pos:
            assert splicer._is_non_overlapping(d_i, pos)

    # 同被试限制模式
    splicer_same = TrainTimeDonorSplicer(
        words=words,
        recording_ids=rec_ids,
        subject_indices=subjs,
        onset_seconds=onsets,
        group_probability=1.0,
        min_gap_seconds=4.0,
        allow_cross_subject=False,
    )
    sp_same, n_rep_same, _ = splicer_same.splice_batch_indices(
        batch_idx, np.asarray(sents), np.random.default_rng(1)
    )
    assert n_rep_same > 0
    for pos in range(len(words)):
        assert subjs[int(sp_same[pos])] == subjs[pos]
        assert words[int(sp_same[pos])] == words[pos]

    # 端到端 1-step 冒烟：SignedFirLruAdditiveEncoder + HybridSigLipFullVocabCELoss + DonorSplicing
    dim = 32
    torch.manual_seed(0)
    model = build_brain_embedding_model(
        channel_count=8,
        channel_positions=np.zeros((8, 2), dtype=np.float32),
        subject_count=4,
        config={
            "embedding_dimension": dim,
            "use_transformer": True,
            "context_mode": "grouped",
            "conv": {"hidden": 16, "depth": 2, "initial_linear": 16, "merger_channels": 8, "merger_position_dimension": 8},
            "transformer": {
                "architecture": "signed_fir_lru_additive",
                "heads": 4,
                "head_dimension": 8,
                "fir_left_radius": 3,
                "fir_right_radius": 3,
                "lru_state_dim": 16,
                "bidirectional_lru": True,
            },
        },
    )
    uniq_words = sorted(set(words))
    vocab_embs = F.normalize(torch.randn(len(uniq_words), dim), dim=-1)
    word_to_vec = {w: vocab_embs[i] for i, w in enumerate(uniq_words)}
    loss_mod = build_siglip_loss({"name": "hybrid_siglip_full_vocab_ce", "siglip_weight": 0.5, "ce_weight": 0.5})
    loss_mod.set_vocabulary(uniq_words, vocab_embs, [words.count(w) for w in uniq_words])
    model.context_transformer.set_text_cone_axis(vocab_embs.mean(dim=0))
    model.context_transformer.set_clean_input_mean(torch.zeros(dim))

    n_total = len(words)
    clean_z = F.normalize(torch.randn(n_total, dim), dim=-1)
    targets = torch.stack([word_to_vec[w] for w in words], dim=0)
    preextracted = {
        "train_clean_z": clean_z,
        "train_shifted_z": {},
        "train_meta": {
            "words": words,
            "recording_ids": rec_ids,
            "subject_indices": torch.tensor(subjs, dtype=torch.long),
            "sentence_indices": torch.tensor(sents, dtype=torch.long),
            "onset_seconds": torch.tensor(onsets, dtype=torch.float32),
            "targets": targets,
        },
    }
    tc = {
        "seed": 0,
        "amp": False,
        "learning_rate": 3e-4,
        "weight_decay": 0.01,
        "decoupled_weight_decay": True,
        "donor_splicing": resolve_donor_splicing_config(
            {"donor_splicing": {"enabled": True, "group_probability": 0.5, "min_gap_seconds": 10.0}}
        ),
    }
    opt = build_adamw_for_modules([model.context_transformer, loss_mod], tc)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    batches = [list(range(0, 60)), list(range(60, 120))]
    mean_loss, updates, n_batches, diag = train_one_epoch_siamese_debiased(
        model,
        loss_mod,
        batches,
        preextracted,
        opt,
        scaler,
        torch.device("cpu"),
        tc,
        {"enabled": False},
        epoch_index=0,
    )
    assert np.isfinite(mean_loss) and updates == 2 and n_batches == 2
    assert diag["donor_splicing"]["enabled"] is True
    assert diag["donor_splicing"]["replaced_tokens"] > 0


def test_stage2_progressive_ladder_yaml_configs_resolve_cleanly(monkeypatch, tmp_path):
    monkeypatch.setenv("BRAINDATA_ROOT", str(tmp_path))
    monkeypatch.setenv("BRAINDECODING_MODEL_ROOT", str(tmp_path))
    cfg_dir = PROJECT_ROOT / "configs" / "training" / "siamese_debiased"
    expected_specs = [
        ("pallier2025_full_salience_additive_pure_null_context.yaml", "salience_gated_additive", 1.0, True, 0.0, False),
        ("pallier2025_full_dascoli_salience_additive_pure_null_context.yaml", "salience_gated_additive", 3.0, True, 0.0, False),
        ("pallier2025_full_signed_zero_sink_context.yaml", "salience_gated_additive_v2", 1.0, False, 0.0, False),
        ("pallier2025_full_dascoli_signed_zero_sink_context.yaml", "salience_gated_additive_v2", 3.0, False, 0.0, False),
        ("pallier2025_full_signed_zero_sink_session_calibrated_context.yaml", "salience_gated_additive_v2", 1.0, False, 0.0, False),
        ("pallier2025_full_dascoli_signed_zero_sink_session_calibrated_context.yaml", "salience_gated_additive_v2", 3.0, False, 0.0, False),
        ("pallier2025_full_signed_fir_lru_context.yaml", "signed_fir_lru_additive", 1.0, False, 0.0, False),
        ("pallier2025_full_dascoli_signed_fir_lru_context.yaml", "signed_fir_lru_additive", 3.0, False, 0.0, False),
        ("pallier2025_full_signed_fir_lru_recording_chunk_context.yaml", "signed_fir_lru_additive", 1.0, False, 0.0, False),
        ("pallier2025_full_signed_fir_lru_hybrid_vocab_context.yaml", "signed_fir_lru_additive", 1.0, False, 0.0, False),
        ("pallier2025_full_dascoli_signed_fir_lru_hybrid_vocab_context.yaml", "signed_fir_lru_additive", 3.0, False, 0.0, False),
        ("pallier2025_full_signed_fir_lru_donor_spliced_context.yaml", "signed_fir_lru_additive", 1.0, False, 0.0, True),
        ("pallier2025_full_dascoli_signed_fir_lru_donor_spliced_context.yaml", "signed_fir_lru_additive", 3.0, False, 0.0, True),
        ("pallier2025_full_signed_fir_lru_streaming_lookahead2_context.yaml", "signed_fir_lru_additive", 1.0, False, 0.0, True),
        ("pallier2025_full_dascoli_signed_fir_lru_streaming_lookahead2_context.yaml", "signed_fir_lru_additive", 3.0, False, 0.0, True),
    ]
    for filename, arch, win_sec, siam_en, eta_tr, splice_en in expected_specs:
        cfg = load_yaml_with_extends(cfg_dir / filename)
        assert cfg["model"]["transformer"]["architecture"] == arch, filename
        assert float(cfg["dataset"]["window_seconds"]) == pytest.approx(win_sec), filename
        assert bool(cfg["siamese_debiased"]["enabled"]) is siam_en, filename
        assert float(cfg["siamese_debiased"]["eta_train"]) == pytest.approx(eta_tr), filename
        assert bool(cfg["training"].get("donor_splicing", {}).get("enabled", False)) is splice_en, filename
        assert cfg["training"]["early_stop_metric"] == "vocab250", filename
        if "dascoli" in filename:
            assert cfg["dataset"]["split_policy"] == "dascoli_sequence_hash", filename
            assert cfg["dataset"].get("context_grouping_mode", "sentence") == "sentence", filename
        if "recording_chunk" in filename:
            assert cfg["dataset"]["context_grouping_mode"] == "recording_chunk"
            assert int(cfg["dataset"]["recording_chunk_words"]) == 64
        if "streaming_lookahead2" in filename:
            assert int(cfg["model"]["transformer"]["fir_right_radius"]) == 2
            assert bool(cfg["model"]["transformer"]["bidirectional_lru"]) is False


def test_train_pallier_notebook_stage_f_contracts(monkeypatch, tmp_path):
    import json
    import re

    monkeypatch.setenv("BRAINDATA_ROOT", str(tmp_path))
    monkeypatch.setenv("BRAINDECODING_MODEL_ROOT", str(tmp_path))
    nb_path = PROJECT_ROOT / "scripts" / "colab" / "train_pallier.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells_by_id = {c.get("id"): c for c in nb["cells"]}
    expected_ids = [
        "pal-stage-f-md",
        "pal-f0-r0-pure-null",
        "pal-f1-r1-signed-zero-sink",
        "pal-f2-r2-session-calibrated",
        "pal-f3-r3-fir-lru",
        "pal-f4-r4-hybrid-and-spliced",
        "pal-f5-streaming-r2",
        "pal-f6-eval-stage2-ladder-n58",
    ]
    cell_ids = [c.get("id") for c in nb["cells"]]
    for cid in expected_ids:
        assert cid in cells_by_id, f"缺少 Stage F cell: {cid}"
    stage_f_positions = [cell_ids.index(cid) for cid in expected_ids]
    assert stage_f_positions == sorted(stage_f_positions), "Stage F 单元格顺序错乱"

    yaml_refs = set()
    for cid in expected_ids[1:]:
        src = "".join(cells_by_id[cid]["source"])
        assert src.startswith("%%shell\n"), cid
        assert "PYTHONUNBUFFERED=1" in src, cid
        assert "MyDrive/BrainDecoding_v2/scratch_runs" in src, cid
        if cid != "pal-f6-eval-stage2-ladder-n58":
            assert "BRAINDECODING_PREEXTRACTED_DIR=/content/drive/MyDrive/BrainDecoding_v2/preextracted_cache" in src, cid
        for rel_yaml in re.findall(r"configs/training/siamese_debiased/[A-Za-z0-9_]+\.yaml", src):
            yaml_refs.add(rel_yaml)
            full_path = PROJECT_ROOT / rel_yaml
            assert full_path.exists(), f"Stage F 引用的配置不存在: {rel_yaml}"
            load_yaml_with_extends(full_path)

    assert len(yaml_refs) == 15, f"Stage F 应覆盖全部 15 份双协议阶梯 YAML，实际 {len(yaml_refs)}"
    eval_src = "".join(cells_by_id["pal-f6-eval-stage2-ladder-n58"]["source"])
    assert "evaluate_dascoli_comparison.py" in eval_src
    for expected_tok in (
        "pallier2025_n58_protocol_b_stage2_ladder_3s",
        "pallier2025_n58_protocol_a_stage2_ladder_1s",
        "B_R0_PureNull",
        "B_R3_FirLru",
        "B_StreamR2",
        "A_R3b_RecChunk",
        "A_StreamR2",
    ):
        assert expected_tok in eval_src, expected_tok


def test_resolve_amp_dtype_auto_fallback_on_non_bf16_gpu(monkeypatch):
    import braindecoding.training.word_encoder_training as wet

    monkeypatch.setattr(wet, "_BF16_FALLBACK_WARNED", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (7, 5))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **kw: "Tesla T4")
    assert wet.resolve_amp_dtype({"precision": "bf16-mixed"}) == torch.float16
    assert wet.resolve_amp_dtype(torch.bfloat16) == torch.float16
    assert wet.resolve_amp_dtype({"precision": "bf16-mixed"}, allow_bf16_fallback=False) == torch.bfloat16
    assert wet.resolve_amp_dtype({"precision": "fp32"}) == torch.float32

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (8, 9))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **kw: True)
    assert wet.resolve_amp_dtype({"precision": "bf16-mixed"}) == torch.bfloat16


def test_spatial_single_subject_eval_fast_path_matches_bmm():
    from braindecoding.models.spatial import SpatialChannelMerger, SubjectLinear

    torch.manual_seed(7)
    pos = torch.rand(12, 2)
    merger = SpatialChannelMerger(
        pos,
        output_channels=10,
        position_dimension=8,
        subject_count=5,
        per_subject=True,
        dropout_radius=0.0,
    ).eval()
    subj_lin = SubjectLinear(5, 10, output_channels=16, bias=True, initialization="normal").eval()

    x = torch.randn(16, 12, 25)
    s_uniform = torch.full((16,), 3, dtype=torch.long)
    # 对比单被试 eval 快路径与逐样本 bmm 路径（通过附加 1 个不同被试样本触发通用 bmm 路径）
    x_mixed = torch.cat([x, x[:1]], dim=0)
    s_mixed = torch.cat([s_uniform, torch.tensor([1], dtype=torch.long)], dim=0)

    with torch.no_grad():
        m_fast = merger(x, s_uniform)
        m_bmm = merger(x_mixed, s_mixed)[:16]
        assert torch.allclose(m_fast, m_bmm, atol=1e-5)

        l_fast = subj_lin(m_fast, s_uniform)
        l_bmm = subj_lin(m_mixed := merger(x_mixed, s_mixed), s_mixed)[:16]
        assert torch.allclose(l_fast, l_bmm, atol=1e-5)


def test_recording_grouped_fast_preextraction_matches_read_meg_and_reuses_r2_cache(
    monkeypatch, tmp_path
):
    import json
    import pandas as pd

    from braindecoding.data.text_embeddings import save_text_embedding_cache
    from braindecoding.data.word_window_dataset import WordWindowDataset
    from braindecoding.training.debiased_preextraction import (
        _extract_word_window_dataset_multi_shift_fast,
        preextract_frozen_cnn_features,
    )

    meg_dir = tmp_path / "meg_50hz"
    meg_dir.mkdir(parents=True)
    n_ch, sr_hz, rec_len = 8, 50.0, 2000
    rng = np.random.default_rng(42)
    ch_names = [f"MEG{i:04d}" for i in range(n_ch)]
    sensor_xyz = rng.normal(size=(n_ch, 3)).astype(np.float32).tolist()
    vocab = ["le", "petit", "prince", "dit"]
    dim = 32
    emb_mat = rng.normal(size=(len(vocab), dim)).astype(np.float32)
    emb_mat /= np.linalg.norm(emb_mat, axis=1, keepdims=True)
    text_cfg = {
        "model_name": "unit-test",
        "layer_fraction": 0.5,
        "token_aggregation": "mean",
        "embedding_dimension": dim,
        "word_normalization": "canonical_standard_word",
    }
    text_npz = tmp_path / "embeddings.npz"
    save_text_embedding_cache(text_npz, vocab, emb_mat, text_cfg)

    rows = []
    ev_id = 0
    for s_idx, subj in enumerate(["sub-01", "sub-02"]):
        for run_i, split_name in ((1, "train"), (2, "train"), (3, "val")):
            rec_id = f"{subj}_run-{run_i:02d}"
            rel = f"{subj}/{rec_id}.npy"
            sig_path = meg_dir / rel
            sig_path.parent.mkdir(parents=True, exist_ok=True)
            sig = rng.normal(size=(n_ch, rec_len)).astype(np.float32)
            np.save(sig_path, sig)
            sig_path.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "recording_id": rec_id,
                        "output_sampling_rate_hz": sr_hz,
                        "source_sampling_rate_hz": sr_hz,
                        "source_first_samp": 0,
                        "dtype": "float32",
                        "channel_count": n_ch,
                        "channel_names": ch_names,
                        "sensor_xyz": sensor_xyz,
                    }
                ),
                encoding="utf-8",
            )
            for k in range(18):
                rows.append(
                    {
                        "事件编号": f"ev-{ev_id}",
                        "受试者": subj,
                        "记录编号": rec_id,
                        "运行编号": f"run-{run_i:02d}",
                        "记录内序号": k,
                        "上下文编号": f"{rec_id}:s{k // 6}",
                        "开始时间": 1.0 + k * 0.6,
                        "结束时间": 1.3 + k * 0.6,
                        "词": vocab[k % len(vocab)],
                        "标准词": vocab[k % len(vocab)],
                        "数据划分": split_name,
                        "划分单元": f"{rec_id}",
                        "材料编号": f"mat-{run_i:02d}",
                        "排除原因": "",
                        "是否可训练": True,
                        "信号相对路径": rel,
                    }
                )
                ev_id += 1

    full_df = pd.DataFrame(rows)
    train_df = full_df[full_df["数据划分"] == "train"].reset_index(drop=True)
    val_df = full_df[full_df["数据划分"] == "val"].reset_index(drop=True)

    def _make_ds(df_part, *, highpass_mode="moving_average"):
        return WordWindowDataset(
            df_part,
            meg_cache_dir=meg_dir,
            text_embedding_path=text_npz,
            text_embedding_config=text_cfg,
            dataset_config={
                "subjects": ["sub-01", "sub-02"],
                "window_seconds": 1.0,
                "window_start_offset_seconds": 0.0,
                "baseline_seconds": 0.5,
                "clamp": 5.0,
                "target_sampling_rate_hz": sr_hz,
                "causal_highpass_mode": highpass_mode,
                "causal_highpass_hz": 0.5 if highpass_mode == "butterworth_iir" else 0.0,
                "causal_highpass_order": 2,
                "preroll_seconds": 15.0,
            },
            preroll_source_table=train_df,
        )

    train_ds = _make_ds(train_df)
    val_ds = _make_ds(val_df)

    torch.manual_seed(0)
    def _build_stage2_model(sess_cal: bool):
        return build_brain_embedding_model(
            channel_count=n_ch,
            channel_positions=train_ds.channel_positions,
            subject_count=2,
            config={
                "embedding_dimension": dim,
                "use_transformer": True,
                "context_mode": "grouped",
                "conv": {
                    "hidden": 16,
                    "depth": 2,
                    "initial_linear": 16,
                    "merger_channels": 8,
                    "merger_position_dimension": 8,
                },
                "transformer": {
                    "architecture": "signed_fir_lru_additive",
                    "heads": 4,
                    "head_dimension": 8,
                    "fir_left_radius": 2,
                    "fir_right_radius": 2,
                    "lru_state_dim": 8,
                    "session_calibration": {"enabled": sess_cal, "shrinkage_m0": 50.0, "lag_gap": 2, "alpha": 1.0},
                },
            },
        )

    m_r1 = _build_stage2_model(sess_cal=False).eval()
    m_r2 = _build_stage2_model(sess_cal=True).eval()
    m_r2.brain_encoder.load_state_dict(m_r1.brain_encoder.state_dict())

    # 1. 验证多错位极速录音路径与逐事件 read_meg (Clean 0s + Pre-Roll -5s + Circular -5s) 严格一致
    fast_preroll, _, _ = _extract_word_window_dataset_multi_shift_fast(
        m_r1,
        train_ds,
        shifts=(0.0, -5.0),
        device=torch.device("cpu"),
        batch_size=11,
        amp=False,
        shift_mode="preroll",
        preroll_seconds=15.0,
        show_progress=False,
        store_dtype=torch.float32,
    )
    for sh_sec in (0.0, -5.0):
        train_ds.shift_mode = "preroll"
        train_ds.temporal_shift_seconds = sh_sec
        train_ds.temporal_shift_samples = int(round(sh_sec * sr_hz))
        if sh_sec < 0.0:
            train_ds.ensure_preroll_buffers(sh_sec, shift_mode="preroll", preroll_seconds=15.0)
        ref_x = torch.stack([torch.from_numpy(train_ds.read_meg(i)) for i in range(len(train_ds))], dim=0)
        with torch.inference_mode():
            ref_z = F.normalize(m_r1.brain_encoder(ref_x, train_ds._subject_index_tensors), dim=-1)
        assert torch.allclose(fast_preroll[sh_sec], ref_z, atol=1e-5), f"shift={sh_sec}"

    fast_circ, _, _ = _extract_word_window_dataset_multi_shift_fast(
        m_r1,
        train_ds,
        shifts=(-5.0,),
        device=torch.device("cpu"),
        batch_size=13,
        amp=False,
        shift_mode="deterministic_circular",
        show_progress=False,
        store_dtype=torch.float32,
    )
    train_ds.shift_mode = "deterministic_circular"
    train_ds.temporal_shift_seconds = -5.0
    train_ds.temporal_shift_samples = int(round(-5.0 * sr_hz))
    ref_x_c = torch.stack([torch.from_numpy(train_ds.read_meg(i)) for i in range(len(train_ds))], dim=0)
    with torch.inference_mode():
        ref_z_c = F.normalize(m_r1.brain_encoder(ref_x_c, train_ds._subject_index_tensors), dim=-1)
    assert torch.allclose(fast_circ[-5.0], ref_z_c, atol=1e-5)

    # 重置 shift
    train_ds.temporal_shift_seconds = 0.0
    train_ds.temporal_shift_samples = 0

    # 2. 验证 BRAINDECODING_PREEXTRACTED_DIR 重定向 + R1 -> R2 零重跑 CNN 复用
    override_dir = tmp_path / "drive_preextracted"
    monkeypatch.setenv("BRAINDECODING_PREEXTRACTED_DIR", str(override_dir))

    b_r1 = preextract_frozen_cnn_features(
        m_r1,
        train_ds,
        val_ds,
        dataset="pallier2025_full",
        subset_tag="test-n02",
        word_ckpt_sha256="deadbeef1234",
        window_seconds=1.0,
        shift_seconds=(),
        device=torch.device("cpu"),
        batch_size=16,
        amp=False,
        cache_to_disk=True,
        show_progress=False,
    )
    assert b_r1["cache_file"] is not None
    assert str(b_r1["cache_file"]).startswith(str(override_dir))

    # 给 m_r2.brain_encoder 挂调用计数器，断言 R2 复用 R1 原始 Clean 0s 缓存时 CNN 调用次数严格为 0
    cnn_calls = {"n": 0}
    orig_fwd = m_r2.brain_encoder.forward

    def _counting_fwd(*args, **kwargs):
        cnn_calls["n"] += 1
        return orig_fwd(*args, **kwargs)

    monkeypatch.setattr(m_r2.brain_encoder, "forward", _counting_fwd)
    b_r2 = preextract_frozen_cnn_features(
        m_r2,
        train_ds,
        val_ds,
        dataset="pallier2025_full",
        subset_tag="test-n02",
        word_ckpt_sha256="deadbeef1234",
        window_seconds=1.0,
        shift_seconds=(),
        device=torch.device("cpu"),
        batch_size=16,
        amp=False,
        cache_to_disk=True,
        show_progress=False,
    )
    assert cnn_calls["n"] == 0, "R2 应直接复用 R1 的 Clean 0s 原始缓存而不重跑 Stage-1 CNN"
    assert b_r2["session_calibrated"] is True
    assert b_r2["train_clean_z"].shape == b_r1["train_clean_z"].shape

    # 3. 反向顺序验证：在干净目录先跑 R2，再跑 R1 也必须零重跑 CNN
    override_dir2 = tmp_path / "drive_preextracted_rev"
    monkeypatch.setenv("BRAINDECODING_PREEXTRACTED_DIR", str(override_dir2))
    m_r2_fresh = _build_stage2_model(sess_cal=True).eval()
    m_r2_fresh.brain_encoder.load_state_dict(m_r1.brain_encoder.state_dict())
    preextract_frozen_cnn_features(
        m_r2_fresh,
        train_ds,
        val_ds,
        dataset="pallier2025_full",
        subset_tag="test-n02",
        word_ckpt_sha256="cafebabe5678",
        window_seconds=1.0,
        shift_seconds=(),
        device=torch.device("cpu"),
        batch_size=16,
        amp=False,
        cache_to_disk=True,
        show_progress=False,
    )
    cnn_calls_r1 = {"n": 0}
    orig_fwd_r1 = m_r1.brain_encoder.forward

    def _counting_fwd_r1(*args, **kwargs):
        cnn_calls_r1["n"] += 1
        return orig_fwd_r1(*args, **kwargs)

    monkeypatch.setattr(m_r1.brain_encoder, "forward", _counting_fwd_r1)
    b_r1_hit = preextract_frozen_cnn_features(
        m_r1,
        train_ds,
        val_ds,
        dataset="pallier2025_full",
        subset_tag="test-n02",
        word_ckpt_sha256="cafebabe5678",
        window_seconds=1.0,
        shift_seconds=(),
        device=torch.device("cpu"),
        batch_size=16,
        amp=False,
        cache_to_disk=True,
        show_progress=False,
    )
    assert cnn_calls_r1["n"] == 0, "先跑 R2 后再跑 R1 也应直接命中原始 Clean 0s 缓存"
    assert b_r1_hit["loaded_from_disk"] is True


def test_memmap_backed_preextraction_and_mmap_pt_roundtrip(tmp_path):
    import gc
    import tempfile

    from braindecoding.training.debiased_preextraction import (
        _alloc_disk_memmap_tensor,
        _load_preextracted_pt,
    )

    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        ref = torch.randn(64, 32, dtype=torch.float32).to(dtype=dtype)
        pt_path = tmp_path / f"cache_{str(dtype).split('.')[-1]}.pt"
        tmp_dir = tempfile.TemporaryDirectory(prefix="test_preextract_mm_")
        try:
            t_mm, mm = _alloc_disk_memmap_tensor(
                Path(tmp_dir.name), "z_test", (64, 32), dtype
            )
            t_mm.copy_(ref)
            torch.save({"train_clean_z": t_mm}, pt_path)
            del t_mm, mm
        finally:
            gc.collect()
            tmp_dir.cleanup()

        loaded = _load_preextracted_pt(pt_path)
        assert loaded["train_clean_z"].dtype == dtype
        assert torch.equal(loaded["train_clean_z"], ref)
        del loaded
        gc.collect()
