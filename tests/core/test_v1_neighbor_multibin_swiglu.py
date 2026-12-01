"""V1_NoShift 邻居侧多时域干道分箱 + 超轻量无-LN 词内 SwiGLU 单变量并联分支与全词表评估单测。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from braindecoding.config import load_yaml_with_extends
from braindecoding.evaluation.dascoli_comparison_evaluation import (
    format_dascoli_comparison_table,
    run_dascoli_comparison_evaluation,
)
from braindecoding.losses import build_siglip_loss
from braindecoding.models import (
    SalienceGatedAdditiveEncoder,
    build_brain_embedding_model,
)
from braindecoding.models.brain_encoder import DilatedConvEncoder
from braindecoding.optimizers import build_adamw_for_modules
from braindecoding.training.debiased_preextracted_eval import (
    encode_from_preextracted_cnn,
)
from braindecoding.training.debiased_preextraction import (
    preextract_frozen_cnn_features,
)
from braindecoding.training.siamese_debiased_training import (
    train_one_epoch_siamese_debiased,
)
from braindecoding.training.word_encoder_training import (
    SentenceBatchSampler,
    encode_loader,
    make_loader,
)
from tests.core.test_dascoli_dual_protocol_comparison import (
    _make_synthetic_pallier_cache,
)


def _tiny_conv_cfg(hidden: int = 16, depth: int = 5) -> dict:
    return {
        "merger_channels": 8,
        "merger_position_dimension": 8,
        "merger_per_subject": True,
        "merger_dropout": 0.0,
        "initial_linear": 16,
        "hidden": hidden,
        "depth": depth,
        "kernel_size": 3,
        "dilation_growth": 2,
        "dilation_period": 5,
        "dropout_input": 0.0,
        "convolution_dropout": 0.0,
        "batch_norm": True,
        "gelu": True,
        "skip": True,
        "glu_every": 2,
        "glu_context": 1,
        "temporal_attention_hidden": 16,
    }


def _tiny_positions(channels: int = 8) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.uniform(0.0, 1.0, size=(channels, 2)).astype(np.float32)


def test_dilated_conv_encode_with_trunk_bins_shapes_and_z_equivalence():
    """DilatedConvEncoder.encode_with_trunk_bins 零 state_dict 改动且 z 与 forward 逐位等价。"""
    torch.manual_seed(0)
    enc = DilatedConvEncoder(
        channel_positions=_tiny_positions(8),
        subject_count=3,
        output_dimension=32,
        config=_tiny_conv_cfg(hidden=16, depth=5),
    ).eval()
    assert enc.trunk_channels == 16

    subj = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    sig_1s = torch.randn(4, 8, 50)
    sig_3s = torch.randn(4, 8, 150)
    with torch.no_grad():
        z_ref_1s = enc(sig_1s, subj)
        z_bin_1s, bins_1s = enc.encode_with_trunk_bins(sig_1s, subj, bin_steps=10)
        z_ref_3s = enc(sig_3s, subj)
        z_bin_3s, bins_3s = enc.encode_with_trunk_bins(sig_3s, subj, bin_steps=10)

    assert torch.allclose(z_ref_1s, z_bin_1s, atol=1e-6)
    assert torch.allclose(z_ref_3s, z_bin_3s, atol=1e-6)
    assert tuple(bins_1s.shape) == (4, 5 * 16)
    assert tuple(bins_3s.shape) == (4, 15 * 16)


def test_v1_default_state_dict_backward_compat_and_param_groups():
    """关闭开关时 V1 state_dict 零新增键；开启时参数 ~0.39M 且优化器正确分离 wd=0.04 与 logits 无衰减。"""
    v1_plain = SalienceGatedAdditiveEncoder(
        1024,
        {
            "heads": 16,
            "head_dimension": 32,
            "max_relative_distance": 24,
            "residual_max_norm": 0.65,
        },
    )
    plain_keys = set(v1_plain.state_dict().keys())
    assert plain_keys == {
        "gate_proj.weight",
        "gate_proj.bias",
        "value_proj.weight",
        "rel_pos_logits",
        "out_proj.weight",
        "clean_input_mean",
        "clean_input_mean_ready",
        "psi_clean_ema",
        "psi_clean_ema_ready",
    }
    assert v1_plain.uses_pre_head_features is False
    assert v1_plain.use_h_bins_pca is False

    v1_nb = SalienceGatedAdditiveEncoder(
        1024,
        {
            "heads": 16,
            "head_dimension": 32,
            "max_relative_distance": 24,
            "residual_max_norm": 0.65,
            "neighbor_multibin_swiglu": True,
            "neighbor_bin_steps": 10,
            "bin_feature_dimension": 800,
            "h_bins_pca_dim": 128,
            "neighbor_swiglu_heads": 8,
            "neighbor_swiglu_head_dimension": 32,
            "neighbor_swiglu_hidden_dimension": 256,
            "neighbor_swiglu_dropout": 0.35,
            "neighbor_swiglu_max_relative_distance": 8,
        },
    )
    delta_params = sum(p.numel() for p in v1_nb.parameters()) - sum(
        p.numel() for p in v1_plain.parameters()
    )
    assert 380_000 <= delta_params <= 410_000

    opt = build_adamw_for_modules(
        [v1_nb],
        {
            "learning_rate": 3e-4,
            "weight_decay": 0.01,
            "neighbor_swiglu_weight_decay": 0.04,
            "decoupled_weight_decay": True,
        },
    )
    wd_by_param = {}
    for group in opt.param_groups:
        for param in group["params"]:
            wd_by_param[id(param)] = float(group["weight_decay"])

    assert wd_by_param[id(v1_nb.neighbor_swiglu_w12.weight)] == pytest.approx(0.04)
    assert wd_by_param[id(v1_nb.neighbor_swiglu_w3.weight)] == pytest.approx(0.04)
    assert wd_by_param[id(v1_nb.neighbor_swiglu_out_proj.weight)] == pytest.approx(0.04)
    assert wd_by_param[id(v1_nb.neighbor_swiglu_pos_logits)] == pytest.approx(0.0)
    assert wd_by_param[id(v1_nb.neighbor_swiglu_neg_logits)] == pytest.approx(0.0)
    assert wd_by_param[id(v1_nb.neighbor_swiglu_sink_logits)] == pytest.approx(0.0)
    assert wd_by_param[id(v1_nb.value_proj.weight)] == pytest.approx(0.01)
    assert wd_by_param[id(v1_nb.rel_pos_logits)] == pytest.approx(0.0)


def test_v1_neighbor_multibin_strict_delta_zero_invariance_and_radius_bound():
    """红队门禁 #1：严禁目标词自身 Δ=0 与超半径 |Δ|>8 的分箱特征影响目标词输出。"""
    torch.manual_seed(42)
    enc = SalienceGatedAdditiveEncoder(
        32,
        {
            "heads": 4,
            "head_dimension": 8,
            "max_relative_distance": 16,
            "residual_max_norm": 0.65,
            "attention_dropout": 0.0,
            "neighbor_multibin_swiglu": True,
            "bin_feature_dimension": 40,
            "h_bins_pca_dim": 16,
            "neighbor_swiglu_heads": 4,
            "neighbor_swiglu_head_dimension": 8,
            "neighbor_swiglu_hidden_dimension": 32,
            "neighbor_swiglu_dropout": 0.0,
            "neighbor_swiglu_max_relative_distance": 4,
        },
    )
    # 放大出投影以让任何泄漏立即显性暴露
    with torch.no_grad():
        enc.neighbor_swiglu_w3.weight.normal_(0.0, 0.5)
        enc.neighbor_swiglu_out_proj.weight.normal_(0.0, 0.5)
        enc.set_clean_input_mean(F.normalize(torch.randn(32), dim=-1))
        enc.psi_clean_ema.zero_()
        enc.psi_clean_ema_ready.fill_(True)
        enc.neighbor_swiglu_psi_clean_ema.zero_()
        enc.neighbor_swiglu_psi_clean_ema_ready.fill_(True)
    enc.eval()

    seq_len = 12
    z = F.normalize(torch.randn(seq_len, 32), dim=-1)
    bins_pca = torch.randn(seq_len, 16)
    groups = torch.zeros(seq_len, dtype=torch.long)

    with torch.no_grad():
        base_out = enc(z, groups, self_features=bins_pca)
        # 1. 剧烈扰动目标词 idx=5 自身的 h_bins_pca -> 目标位 5 输出必须逐位不变（Δ=0 严格屏蔽）
        bins_perturb_self = bins_pca.clone()
        bins_perturb_self[5] += 1000.0
        out_self = enc(z, groups, self_features=bins_perturb_self)
        assert torch.max(torch.abs(out_self[5] - base_out[5])).item() == 0.0

        # 同步验证 target_col_idx 单目标剪枝路径
        mask = torch.ones((1, seq_len), dtype=torch.bool)
        q_idx = torch.tensor([5], dtype=torch.long)
        base_q = enc.forward_padded(
            z.unsqueeze(0), mask, self_padded=bins_pca.unsqueeze(0), target_col_idx=q_idx
        )
        self_q = enc.forward_padded(
            z.unsqueeze(0),
            mask,
            self_padded=bins_perturb_self.unsqueeze(0),
            target_col_idx=q_idx,
        )
        assert torch.max(torch.abs(self_q - base_q)).item() == 0.0
        assert torch.allclose(base_q[0], base_out[5], atol=1e-5)

        # 2. 扰动半径外邻居 idx=10 (|Δ|=5 > R=4) -> 目标位 5 输出仍必须逐位不变
        bins_perturb_far = bins_pca.clone()
        bins_perturb_far[10] += 1000.0
        out_far = enc(z, groups, self_features=bins_perturb_far)
        assert torch.max(torch.abs(out_far[5] - base_out[5])).item() == 0.0

        # 3. 扰动近邻 idx=6 (Δ=+1 <= R=4) -> 目标位 5 输出必须发生真实变化
        bins_perturb_near = bins_pca.clone()
        bins_perturb_near[6] += 10.0
        out_near = enc(z, groups, self_features=bins_perturb_near)
        assert torch.max(torch.abs(out_near[5] - base_out[5])).item() > 1e-3

        # 4. 单词句 (L=1) 严格不受邻居分支影响且无 NaN
        z_one = F.normalize(torch.randn(1, 32), dim=-1)
        b_one = torch.randn(1, 16) * 50.0
        y_one_a = enc(z_one, torch.zeros(1, dtype=torch.long), self_features=b_one)
        y_one_b = enc(z_one, torch.zeros(1, dtype=torch.long), self_features=torch.zeros_like(b_one))
        assert torch.isfinite(y_one_a).all()
        assert torch.max(torch.abs(y_one_a - y_one_b)).item() == 0.0


def test_v1_neighbor_multibin_synthetic_overlap_ruler_redteam():
    """红队门禁 #2：合成强相关重叠高斯流下，邻居多时域 SwiGLU 线性聚合输出与重叠度 ρ 无量尺相关且严锁锥轴。"""
    torch.manual_seed(123)
    dim = 32
    pca_dim = 16
    enc = SalienceGatedAdditiveEncoder(
        dim,
        {
            "heads": 4,
            "head_dimension": 8,
            "max_relative_distance": 8,
            "residual_max_norm": 0.65,
            "attention_dropout": 0.0,
            "neighbor_multibin_swiglu": True,
            "bin_feature_dimension": 32,
            "h_bins_pca_dim": pca_dim,
            "neighbor_swiglu_heads": 4,
            "neighbor_swiglu_head_dimension": 8,
            "neighbor_swiglu_hidden_dimension": 32,
            "neighbor_swiglu_dropout": 0.0,
            "neighbor_swiglu_max_relative_distance": 4,
        },
    ).eval()
    with torch.no_grad():
        enc.neighbor_swiglu_w3.weight.normal_(0.0, 0.2)
        enc.neighbor_swiglu_out_proj.weight.normal_(0.0, 0.2)
        u0 = F.normalize(torch.randn(dim), dim=-1)
        enc.set_clean_input_mean(u0)
        # 用独立标准正态校准 EMA，确保零均值居中
        ref_b = torch.randn(4096, pca_dim)
        u_g, u_v = enc.neighbor_swiglu_w12(ref_b).chunk(2, dim=-1)
        ref_psi = enc.neighbor_swiglu_w3(F.silu(u_g) * u_v)
        enc.neighbor_swiglu_psi_clean_ema.copy_(ref_psi.mean(dim=0))
        enc.neighbor_swiglu_psi_clean_ema_ready.fill_(True)
        enc.psi_clean_ema.zero_()
        enc.psi_clean_ema_ready.fill_(True)

    # 构造 4000 条 3 词合成句，相邻窗重叠相关系数 ρ 在 [0.0, 0.9] 均匀变化
    n_sent = 4000
    rhos = torch.linspace(0.0, 0.9, n_sent)
    e0 = torch.randn(n_sent, pca_dim)
    e1 = torch.randn(n_sent, pca_dim)
    e2 = torch.randn(n_sent, pca_dim)
    s_rho = rhos.unsqueeze(-1)
    c_rho = torch.sqrt((1.0 - rhos * rhos).clamp(min=0.0)).unsqueeze(-1)
    # AR(1) 构造精确相邻相关性 Corr(b_t, b_{t+1}) = ρ
    b0 = e0
    b1 = s_rho * b0 + c_rho * e1
    b2 = s_rho * b1 + c_rho * e2
    bins_pad = torch.stack([b0, b1, b2], dim=1)  # [N, 3, pca_dim]

    z_pad = F.normalize(torch.randn(n_sent, 3, dim), dim=-1)
    mask = torch.ones((n_sent, 3), dtype=torch.bool)

    with torch.no_grad():
        # 单独检验邻居分支输出 ctx_nb 对任意随机词方向 e_w 的投影与重叠度 ρ 相关性接近 0
        # （令主支路 out_proj=0 以隔离测量邻居并联分支本身）
        enc.out_proj.weight.zero_()
        y_out = enc.forward_padded(z_pad, mask, self_padded=bins_pad)

        # 1. 严格锥轴锁：c_out = y_out · u0 必须严格等于 c_in = z_pad · u0
        c_in = (z_pad * u0.view(1, 1, -1)).sum(dim=-1)
        c_out = (y_out * u0.view(1, 1, -1)).sum(dim=-1)
        assert torch.max(torch.abs(c_out - c_in)).item() < 1e-5

        # 2. 邻居分支跨词聚合输出 g_nb 在中心词位 t=1 上对任意词向量投影与 ρ 的相关系数近 0
        bins_flat = bins_pad.reshape(-1, pca_dim)
        ug, uv = enc.neighbor_swiglu_w12(bins_flat).chunk(2, dim=-1)
        psi_nb = (
            enc.neighbor_swiglu_w3(F.silu(ug) * uv)
            - enc.neighbor_swiglu_psi_clean_ema.unsqueeze(0)
        ).view(n_sent, 3, 4, 8)
        w_nb = enc._compute_neighbor_signed_weight_table()  # [4, 8]
        # t=1 的邻居偏移为 Δ=-1 (idx=3) 与 Δ=+1 (idx=4)
        g_nb_t1 = enc.neighbor_swiglu_out_proj(
            (
                w_nb[:, 3].view(1, 4, 1) * psi_nb[:, 0]
                + w_nb[:, 4].view(1, 4, 1) * psi_nb[:, 2]
            ).reshape(n_sent, -1)
        )
        probe_dirs = F.normalize(torch.randn(8, dim), dim=-1)
        proj = g_nb_t1 @ probe_dirs.t()  # [N, 8]
        rhos_np = rhos.numpy()
        max_abs_corr = max(
            abs(float(np.corrcoef(rhos_np, proj[:, k].numpy())[0, 1]))
            for k in range(8)
        )
        assert max_abs_corr < 0.08


def test_v1_neighbor_multibin_preextraction_pca_training_and_full_vocab_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """端到端打通：仅训练集拟合 PCA + Clean 预提取缓存重载 + 1 轮 V1_NoShift 训练 + 全词表评估与表格渲染。"""
    monkeypatch.setenv("BRAINDECODING_CACHE_DIR", str(tmp_path))
    _make_synthetic_pallier_cache(
        tmp_path,
        num_subjects=2,
        num_runs=3,
        sentences_per_run=12,
        words_per_sentence=4,
        channels=8,
        embedding_dim=1024,
    )

    from braindecoding.training import meg_word_task
    from braindecoding.training.workflow_runner import build_workflow_config

    cfg, _ = build_workflow_config(
        "pallier2025_full",
        stage="context",
        seed=0,
        subject="all",
        eval_batch_size=32,
        num_workers=0,
        precision="fp32",
    )
    cfg["dataset"]["window_seconds"] = 1.0
    cfg["dataset"]["baseline_seconds"] = 0.5
    cfg["dataset"]["clamp"] = 5.0
    cfg["dataset"]["expected_meg_channel_count"] = 8
    cfg["model"] = {
        "embedding_dimension": 1024,
        "use_transformer": True,
        "context_mode": "grouped",
        "conv": _tiny_conv_cfg(hidden=16, depth=5),
        "transformer": {
            "architecture": "salience_gated_additive",
            "heads": 4,
            "head_dimension": 4,
            "max_relative_distance": 8,
            "residual_max_norm": 0.65,
            "attention_dropout": 0.0,
            "neighbor_multibin_swiglu": True,
            "neighbor_bin_steps": 10,
            "bin_feature_dimension": 80,  # 5 bins * 16 trunk_channels
            "h_bins_pca_dim": 12,
            "neighbor_swiglu_heads": 4,
            "neighbor_swiglu_head_dimension": 4,
            "neighbor_swiglu_hidden_dimension": 16,
            "neighbor_swiglu_dropout": 0.1,
            "neighbor_swiglu_max_relative_distance": 4,
        },
    }

    event_table = meg_word_task.load_event_table(
        Path(cfg["cache"]["event_table"]),
        subjects=cfg["dataset"]["subjects"],
        trainable_only=True,
    )
    train_df = event_table[event_table["数据划分"] == "train"].reset_index(drop=True)
    val_df = event_table[event_table["数据划分"] == "val"].reset_index(drop=True)
    train_ds = meg_word_task.build_dataset(cfg, train_df)
    val_ds = meg_word_task.build_dataset(cfg, val_df)

    device = torch.device("cpu")
    model = build_brain_embedding_model(
        train_ds.channel_count,
        train_ds.channel_positions,
        train_ds.subject_count,
        cfg["model"],
    ).to(device)
    for p in model.brain_encoder.parameters():
        p.requires_grad = False

    # 1. 首次预提取（训练集拟合 Top-12 各向同性 PCA 并写盘）
    bundle1 = preextract_frozen_cnn_features(
        model,
        train_ds,
        val_ds,
        dataset="pallier2025_full",
        subset_tag="all-n02",
        word_ckpt_sha256="unit_test_v1_nb_sha",
        window_seconds=1.0,
        shift_seconds=(),
        device=device,
        batch_size=32,
        amp=False,
        amp_dtype=torch.float32,
        cache_to_disk=True,
        show_progress=False,
    )
    assert bundle1["loaded_from_disk"] is False
    assert bool(model.context_transformer.h_bins_pca_ready.item()) is True
    assert tuple(bundle1["train_clean_self"].shape) == (len(train_ds), 12)
    assert tuple(bundle1["val_clean_self"].shape) == (len(val_ds), 12)
    pca_proj_ref = model.context_transformer.h_bins_pca_proj.clone()

    # 2. 干净模型从盘重载预提取缓存并恢复 PCA 缓冲区
    model2 = build_brain_embedding_model(
        train_ds.channel_count,
        train_ds.channel_positions,
        train_ds.subject_count,
        cfg["model"],
    ).to(device)
    for p in model2.brain_encoder.parameters():
        p.requires_grad = False
    bundle2 = preextract_frozen_cnn_features(
        model2,
        train_ds,
        val_ds,
        dataset="pallier2025_full",
        subset_tag="all-n02",
        word_ckpt_sha256="unit_test_v1_nb_sha",
        window_seconds=1.0,
        shift_seconds=(),
        device=device,
        batch_size=32,
        amp=False,
        amp_dtype=torch.float32,
        cache_to_disk=True,
        show_progress=False,
    )
    assert bundle2["loaded_from_disk"] is True
    assert bool(model2.context_transformer.h_bins_pca_ready.item()) is True
    assert torch.allclose(model2.context_transformer.h_bins_pca_proj, pca_proj_ref, atol=1e-6)

    # 3. 执行 1 轮 V1_NoShift 预提取训练与验证编码（并核对与在线 encode_loader 一致）
    loss_module = build_siglip_loss({"initial_temperature": 10.0, "initial_bias": -10.0}).to(device)
    opt = build_adamw_for_modules(
        [model, loss_module],
        {
            "learning_rate": 1e-3,
            "weight_decay": 0.01,
            "neighbor_swiglu_weight_decay": 0.04,
            "decoupled_weight_decay": True,
        },
    )
    train_sampler = SentenceBatchSampler(
        train_ds.table["runtime_context_uid"].to_numpy(),
        batch_size=32,
        shuffle=False,
        seed=0,
    )
    val_sampler = SentenceBatchSampler(
        val_ds.table["runtime_context_uid"].to_numpy(),
        batch_size=32,
        shuffle=False,
        seed=0,
    )
    avg_loss, updates, batches, _ = train_one_epoch_siamese_debiased(
        model,
        loss_module,
        train_sampler,
        bundle1,
        opt,
        scaler=torch.amp.GradScaler("cpu", enabled=False),
        device=device,
        training_config={"amp": False, "amp_dtype": "fp32", "seed": 0},
        siamese_config={
            "enabled": False,
            "preextract_frozen_cnn": True,
            "eta_train": 0.0,
            "lambda_null": 0.0,
            "shifts_per_step": 0,
        },
        epoch_index=0,
        show_progress=False,
    )
    assert np.isfinite(float(avg_loss))
    assert updates > 0 and batches > 0

    enc_pre = encode_from_preextracted_cnn(
        model,
        val_sampler,
        bundle1["val_clean_z"],
        bundle1["val_meta"],
        device,
        amp=False,
        amp_dtype=torch.float32,
    )
    val_loader, _ = make_loader(
        val_ds,
        {"eval_batch_size": 32, "num_workers": 0, "preserve_complete_groups": True, "seed": 0},
        shuffle=False,
        group_column="runtime_context_uid",
        batch_size=32,
    )
    enc_online = encode_loader(model, val_loader, device, amp=False, amp_dtype=torch.float32)
    assert torch.allclose(enc_pre["predictions"], enc_online["predictions"], atol=1e-4)

    # 4. 保存检查点并跑 run_dascoli_comparison_evaluation(..., include_full_vocab=True)
    word_cfg = dict(cfg["model"])
    word_cfg["use_transformer"] = False
    word_model = build_brain_embedding_model(
        train_ds.channel_count,
        train_ds.channel_positions,
        train_ds.subject_count,
        word_cfg,
    ).eval()

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    w_ckpt = ckpt_dir / "word.pt"
    c_ckpt = ckpt_dir / "v1_nb.pt"
    torch.save(
        {
            "epoch": 1,
            "model_config": word_cfg,
            "model_state": word_model.state_dict(),
            "subject_ids": list(cfg["dataset"]["subjects"]),
            "config": {"dataset": cfg["dataset"], "model": word_cfg},
        },
        w_ckpt,
    )
    torch.save(
        {
            "epoch": 1,
            "model_config": cfg["model"],
            "model_state": model.state_dict(),
            "subject_ids": list(cfg["dataset"]["subjects"]),
            "config": {"dataset": cfg["dataset"], "model": cfg["model"]},
        },
        c_ckpt,
    )

    report = run_dascoli_comparison_evaluation(
        dataset="pallier2025_full",
        model_specs=[("R1_WordOnly", w_ckpt), ("A_V1_NbMultiBin", c_ckpt)],
        protocol_name="unit_test_v1_nb_fv",
        split="test",
        seed=0,
        vocab_sizes=(10, 5),
        shift_seconds=(-10.0,),
        preroll_seconds=20.0,
        min_gap_seconds=5.0,
        eval_batch_size=32,
        num_workers=0,
        precision="fp32",
        include_full_vocab=True,
        show_progress=False,
    )
    fv_rep = report["full_vocab"]
    assert fv_rep is not None
    assert fv_rep["metadata"]["vocab_size"] == len(set(train_df["标准词"].astype(str)))
    assert len(fv_rep["summary_rows"]) == 2
    assert fv_rep["summary_rows"][1]["fv_clean_medr"] is not None
    assert fv_rep["summary_rows"][1]["fv_spsw_micro_top10"] is not None
    assert "A_V1_NbMultiBin vs R1_WordOnly" in fv_rep["paired_subject_tests_pairwise"]
    table_text = format_dascoli_comparison_table(report)
    assert "Full-Vocab (FV" in table_text
    assert "FV_Mic10" in table_text
    assert "SpSWfv10" in table_text


def test_new_v1_neighbor_multibin_yaml_configs_resolve_and_build():
    """两份双协议 YAML 配置可干净解析并按 800d (1.0s) / 2400d (3.0s) 构模。"""
    repo_root = Path(__file__).resolve().parents[2]
    cfg_a = load_yaml_with_extends(
        repo_root
        / "configs/training/siamese_debiased/pallier2025_full_salience_additive_neighbor_multibin_swiglu_context.yaml"
    )
    cfg_b = load_yaml_with_extends(
        repo_root
        / "configs/training/siamese_debiased/pallier2025_full_dascoli_salience_additive_neighbor_multibin_swiglu_context.yaml"
    )
    assert cfg_a["model"]["transformer"]["neighbor_multibin_swiglu"] is True
    assert cfg_a["model"]["transformer"]["bin_feature_dimension"] == 800
    assert cfg_a["model"]["transformer"]["neighbor_swiglu_max_relative_distance"] == 8
    assert cfg_a["training"]["decoupled_weight_decay"] is True
    assert cfg_a["training"]["neighbor_swiglu_weight_decay"] == pytest.approx(0.04)
    assert cfg_a["siamese_debiased"]["enabled"] is False
    assert cfg_a["siamese_debiased"]["preextract_frozen_cnn"] is True

    assert cfg_b["model"]["transformer"]["neighbor_multibin_swiglu"] is True
    assert cfg_b["model"]["transformer"]["bin_feature_dimension"] == 2400
    assert cfg_b["dataset"]["window_seconds"] == pytest.approx(3.0)
    assert cfg_b["siamese_debiased"]["enabled"] is False
    assert cfg_b["siamese_debiased"]["preextract_frozen_cnn"] is True

    pos = _tiny_positions(306)
    m_a = build_brain_embedding_model(306, pos, 2, cfg_a["model"])
    m_b = build_brain_embedding_model(306, pos, 2, cfg_b["model"])
    assert tuple(m_a.context_transformer.h_bins_pca_proj.shape) == (800, 128)
    assert tuple(m_b.context_transformer.h_bins_pca_proj.shape) == (2400, 128)

    import json

    nb = json.loads(
        (repo_root / "scripts/colab/train_pallier.ipynb").read_text(encoding="utf-8")
    )
    cells_by_id = {c.get("id"): c for c in nb["cells"]}
    assert "pal-f7-v1-neighbor-multibin-train" in cells_by_id
    assert "pal-f8-v1-neighbor-multibin-eval" in cells_by_id
    train_src = "".join(cells_by_id["pal-f7-v1-neighbor-multibin-train"]["source"])
    eval_src = "".join(cells_by_id["pal-f8-v1-neighbor-multibin-eval"]["source"])
    assert "pallier2025_full_dascoli_salience_additive_neighbor_multibin_swiglu_context.yaml" in train_src
    assert "pallier2025_full_salience_additive_neighbor_multibin_swiglu_context.yaml" in train_src
    assert "--include-full-vocab" in eval_src
