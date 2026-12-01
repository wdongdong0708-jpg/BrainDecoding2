"""无点积 ARMA 跨词上下文编码器（近邻有符号零汇 FIR + 远场复数对角线性 RNN / LRU）。

严格遵守 Stage-2 纯词内一元加性防捷径铁律（零跨词 Q·K、零跨词双线性、零输入选择性状态转移、
零汇聚后 FFN/MLP）：
1. 入口可选在线因果全过去录音偏移校准（``CausalPast[-inf, -2]``，``M_0=50``），消除跨被试/录音
   低频漂移（``srf30``），防止长记忆复极点被直流偏移放大；
2. 纯词内一元显著性门控与句外/EMA 零均值中心化：
       psi_j^(h) = sigmoid(w_G^(h)^T z_check_j + b_G^(h)) * (W_V^(h) z_check_j)
3. 严格正交分工的无点积 ARMA 跨词汇聚：
   - 近邻有限有符号零汇核（FIR，默认 ``[-3, +3]``，流式 ``r=2`` 时 ``[-3, +2]``）：
     以正负双分支定分母零汇核精确处理近邻 1–3 词物理重叠 Wiener 去噪、局部搭配与有限前瞻，
     边界缺失位自然归零进入 zero-sink，杜绝边界重归一化句长泄漏；
   - 远场复数对角线性 RNN（LRU，默认前向接管 ``(-inf, -(R_L+1)]``，双向模式后向接管
     ``[+(R_R+1), +inf)``）：以固定非输入依赖的复特征值 ``lambda_k = r_k * exp(i * theta_k)``
     与能量归一化系数 ``gamma_k = sqrt(1 - r_k^2)`` 实现 O(1) 状态平滑长程记忆，保持一阶条件
     期望严格对重叠率盲视；
4. 独立文本锥轴锁（``text_cone_axis``）正交球面软有界残差更新。
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from braindecoding.models.transformer import apply_causal_session_calibration


def _complex_diagonal_lru_scan(
    u_re: torch.Tensor,
    u_im: torch.Tensor,
    r: torch.Tensor,
    theta: torch.Tensor,
    *,
    delay: int = 1,
    reverse: bool = False,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对复数对角线性递推 h_t = diag(r * e^{i theta}) h_{t-1} + u_t 执行精确块向量化扫描。

    Args:
        u_re, u_im: 形状 ``[B, L, M]`` 的 float32 输入（填充位须已清零，且已乘 ``gamma = sqrt(1-r^2)``）。
        r: 形状 ``[M]`` 的 float32 稳定极点半径，满足 ``0 < r < 1``。
        theta: 形状 ``[M]`` 的 float32 极点相角（弧度）。
        delay: 严格位移步数 ``d >= 1``；``reverse=False`` 返回 ``h_{t-d}``（``t < d`` 为 0），
            ``reverse=True`` 返回后向递推的 ``h_{t+d}``（``t + d >= L`` 为 0）。
        reverse: 是否沿序列反向扫描（用于整句双向远场记忆；填充后缀为 0 时结果与右侧填充长度严格无关）。
        chunk_size: 块内精确 Toeplitz GEMM 的分块大小（长录音自动分块传递边界状态，内存 O(L*M)）。

    Returns:
        ``(out_re, out_im)``，形状均为 ``[B, L, M]`` 的 float32 张量。
    """
    bsz, seq_len, state_dim = u_re.shape
    d_step = max(1, int(delay))
    if seq_len <= d_step or bsz == 0 or state_dim == 0:
        return torch.zeros_like(u_re), torch.zeros_like(u_im)

    if reverse:
        u_re_work = torch.flip(u_re, dims=(1,))
        u_im_work = torch.flip(u_im, dims=(1,))
    else:
        u_re_work = u_re
        u_im_work = u_im

    device = u_re_work.device
    log_r = torch.log(r.clamp(min=1e-6, max=0.999999))
    blk = max(1, min(int(chunk_size), seq_len))

    # 预构建单个块（长度 blk）的下三角复幂核 P[m, t, s] = lambda_m^(t - s) (t >= s)
    idx_c = torch.arange(blk, device=device, dtype=torch.long)
    dist_c = idx_c.unsqueeze(1) - idx_c.unsqueeze(0)  # [blk, blk]
    valid_c = (dist_c >= 0).to(dtype=torch.float32)
    dist_pos = dist_c.clamp(min=0).to(dtype=torch.float32)
    mag_c = torch.exp(log_r[:, None, None] * dist_pos[None, :, :]) * valid_c[None, :, :]
    ang_c = theta[:, None, None] * dist_pos[None, :, :]
    p_re_full = mag_c * torch.cos(ang_c)  # [M, blk, blk]
    p_im_full = mag_c * torch.sin(ang_c)  # [M, blk, blk]

    if seq_len <= blk:
        u_re_m = u_re_work.permute(2, 1, 0).contiguous()  # [M, L, B]
        u_im_m = u_im_work.permute(2, 1, 0).contiguous()  # [M, L, B]
        h_re = (
            torch.bmm(p_re_full, u_re_m) - torch.bmm(p_im_full, u_im_m)
        ).permute(2, 1, 0)
        h_im = (
            torch.bmm(p_re_full, u_im_m) + torch.bmm(p_im_full, u_re_m)
        ).permute(2, 1, 0)
    else:
        # 分块扫描：块内精确 GEMM + 块间复指数状态传递，严格等价于逐步递推
        step_pows = (idx_c + 1).to(dtype=torch.float32)  # [blk] = 1..blk
        carry_mag_full = torch.exp(
            log_r[None, :] * step_pows[:, None]
        )  # [blk, M]
        carry_ang_full = theta[None, :] * step_pows[:, None]
        carry_re_full = (carry_mag_full * torch.cos(carry_ang_full)).unsqueeze(
            0
        )  # [1, blk, M]
        carry_im_full = (carry_mag_full * torch.sin(carry_ang_full)).unsqueeze(
            0
        )

        h_re_chunks: list[torch.Tensor] = []
        h_im_chunks: list[torch.Tensor] = []
        carry_re = u_re_work.new_zeros((bsz, state_dim))
        carry_im = u_im_work.new_zeros((bsz, state_dim))

        for start in range(0, seq_len, blk):
            stop = min(start + blk, seq_len)
            c_len = stop - start
            p_re = p_re_full[:, :c_len, :c_len]
            p_im = p_im_full[:, :c_len, :c_len]
            ur_m = u_re_work[:, start:stop, :].permute(2, 1, 0).contiguous()
            ui_m = u_im_work[:, start:stop, :].permute(2, 1, 0).contiguous()
            loc_re = (torch.bmm(p_re, ur_m) - torch.bmm(p_im, ui_m)).permute(
                2, 1, 0
            )
            loc_im = (torch.bmm(p_re, ui_m) + torch.bmm(p_im, ur_m)).permute(
                2, 1, 0
            )
            if start > 0:
                cr = carry_re_full[:, :c_len, :]
                ci = carry_im_full[:, :c_len, :]
                prop_re = carry_re.unsqueeze(1) * cr - carry_im.unsqueeze(1) * ci
                prop_im = carry_re.unsqueeze(1) * ci + carry_im.unsqueeze(1) * cr
                loc_re = loc_re + prop_re
                loc_im = loc_im + prop_im
            carry_re = loc_re[:, -1, :]
            carry_im = loc_im[:, -1, :]
            h_re_chunks.append(loc_re)
            h_im_chunks.append(loc_im)

        h_re = torch.cat(h_re_chunks, dim=1)
        h_im = torch.cat(h_im_chunks, dim=1)

    # 严格右移 delay 步（在已反转坐标系下，右移等价于原坐标系读取 t + delay）
    out_re = torch.zeros_like(h_re)
    out_im = torch.zeros_like(h_im)
    out_re[:, d_step:, :] = h_re[:, :-d_step, :]
    out_im[:, d_step:, :] = h_im[:, :-d_step, :]

    if reverse:
        out_re = torch.flip(out_re, dims=(1,))
        out_im = torch.flip(out_im, dims=(1,))
    return out_re, out_im


class SignedFirLruAdditiveEncoder(nn.Module):
    """近邻有符号零汇 FIR + 远场复数对角线性 RNN（LRU）无点积跨词编码器。"""

    def __init__(self, dimension: int, config: dict | None = None):
        super().__init__()
        cfg = dict(config or {})
        self.dimension = int(dimension)
        self.heads = int(cfg.get("heads", 16))
        self.head_dimension = int(cfg.get("head_dimension", 32))
        self.inner_dimension = self.heads * self.head_dimension

        self.fir_left_radius = int(cfg.get("fir_left_radius", 3))
        self.fir_right_radius = int(cfg.get("fir_right_radius", 3))
        self.lru_state_dim = int(cfg.get("lru_state_dim", 256))
        self.bidirectional_lru = bool(cfg.get("bidirectional_lru", True))
        self.lru_r_min = float(cfg.get("lru_r_min", 0.60))
        self.lru_r_max = float(cfg.get("lru_r_max", 0.96))
        self.lru_r_ceiling = float(cfg.get("lru_r_ceiling", 0.985))
        self.lru_max_phase = float(cfg.get("lru_max_phase", math.pi / 4.0))
        self.lru_chunk_size = int(cfg.get("lru_chunk_size", 128))
        self.lru_enabled = bool(cfg.get("lru_enabled", True)) and self.lru_state_dim > 0

        self.residual_max_norm = float(cfg.get("residual_max_norm", 0.65))
        self.ema_momentum = float(cfg.get("ema_momentum", 0.02))
        self.causal_attention = bool(cfg.get("causal_attention", False))

        if self.dimension <= 0 or self.heads <= 0 or self.head_dimension <= 0:
            raise ValueError("SignedFirLruAdditiveEncoder 维度与头数必须为正整数。")
        if self.fir_left_radius < 0 or self.fir_right_radius < 0:
            raise ValueError("fir_left_radius 与 fir_right_radius 必须为非负整数。")
        if self.residual_max_norm <= 0.0:
            raise ValueError("residual_max_norm 必须为正数。")
        if self.lru_enabled:
            if not (0.0 < self.lru_r_min <= self.lru_r_max < self.lru_r_ceiling < 1.0):
                raise ValueError(
                    "LRU 极点半径范围必须满足 0 < lru_r_min <= lru_r_max < lru_r_ceiling < 1。"
                )

        sess_cfg = (
            dict(cfg.get("session_calibration"))
            if isinstance(cfg.get("session_calibration"), dict)
            else {}
        )
        self.session_calibration_enabled = bool(sess_cfg.get("enabled", False))
        self.session_calibration_m0 = float(sess_cfg.get("shrinkage_m0", 50.0))
        self.session_calibration_lag_gap = int(sess_cfg.get("lag_gap", 2))
        self.session_calibration_alpha = float(sess_cfg.get("alpha", 1.0))

        # 保持与 GroupedTransformerEncoder / V2 对齐的只读属性契约
        self.query_window_radius = None
        self.query_window_left_radius = None
        self.query_window_right_radius = None
        self.chunk_summary_enabled = False
        self.physical_time_gap_bias = None
        self.event_time_interaction_bias = None
        self.local_relative_position_bias = None
        self.is_salience_gated_additive = True
        self.uses_pre_head_features = False
        self.use_h_bins_pca = False

        # 1. 纯词内一元显著性门控与线性值映射
        self.gate_proj = nn.Linear(self.dimension, self.heads, bias=True)
        self.value_proj = nn.Linear(
            self.dimension, self.inner_dimension, bias=False
        )
        self.dropout = nn.Dropout(float(cfg.get("attention_dropout", 0.1)))

        # 2. 近邻有限有符号定分母零汇 FIR 核（覆盖 [-fir_left_radius, +fir_right_radius]）
        self.num_fir_offsets = self.fir_left_radius + self.fir_right_radius + 1
        fir_offsets = torch.arange(
            -self.fir_left_radius,
            self.fir_right_radius + 1,
            dtype=torch.float32,
        )
        base_pos = -0.15 * fir_offsets.abs()
        base_neg = base_pos - 2.0  # 非对称初始化保证 step-0 满秩非零梯度
        self.pos_logits = nn.Parameter(
            base_pos.view(1, self.num_fir_offsets)
            .expand(self.heads, self.num_fir_offsets)
            .clone()
        )
        self.neg_logits = nn.Parameter(
            base_neg.view(1, self.num_fir_offsets)
            .expand(self.heads, self.num_fir_offsets)
            .clone()
        )
        self.sink_logits = nn.Parameter(torch.zeros(self.heads, dtype=torch.float32))
        self.out_proj = nn.Linear(
            self.inner_dimension, self.dimension, bias=False
        )
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=1e-3)

        # 3. 远场复数对角线性 RNN（LRU），严格从 |Δ| >= fir_radius + 1 接管零重叠远场
        if self.lru_enabled:
            self._init_lru_branch("fwd")
            if self.bidirectional_lru and not self.causal_attention:
                self._init_lru_branch("bwd")
            else:
                self.bidirectional_lru = False

        # 4. 持久化中心化与文本锥轴缓冲区
        self.register_buffer(
            "clean_input_mean",
            torch.zeros(self.dimension, dtype=torch.float32),
        )
        self.register_buffer(
            "clean_input_mean_ready",
            torch.tensor(False, dtype=torch.bool),
        )
        self.register_buffer(
            "text_cone_axis",
            torch.zeros(self.dimension, dtype=torch.float32),
        )
        self.register_buffer(
            "text_cone_axis_ready",
            torch.tensor(False, dtype=torch.bool),
        )
        self.register_buffer(
            "psi_clean_ema",
            torch.zeros(self.inner_dimension, dtype=torch.float32),
        )
        self.register_buffer(
            "psi_clean_ema_ready",
            torch.tensor(False, dtype=torch.bool),
        )

    def _init_lru_branch(self, tag: str) -> None:
        m = self.lru_state_dim
        # 确定性分位环初始化，避免跨种子初始化方差并覆盖多时间尺度记忆
        u_grid = torch.linspace(0.0, 1.0, m, dtype=torch.float32)
        # 面积均匀采样 r = sqrt(r_min^2 + u * (r_max^2 - r_min^2))
        r_init = torch.sqrt(
            (self.lru_r_min ** 2)
            + u_grid * ((self.lru_r_max ** 2) - (self.lru_r_min ** 2))
        )
        ratio = (r_init / self.lru_r_ceiling).clamp(min=1e-4, max=0.9999)
        nu_log_init = torch.log(-torch.log(ratio))
        # 低频相角交错分布，使不同极点同时覆盖实衰减与多周期阻尼振荡
        phase_grid = torch.linspace(
            0.0, self.lru_max_phase, m, dtype=torch.float32
        )
        if tag == "bwd":
            phase_grid = phase_grid.flip(0)

        self.register_parameter(f"lru_{tag}_nu_log", nn.Parameter(nu_log_init))
        self.register_parameter(f"lru_{tag}_theta", nn.Parameter(phase_grid))

        b_re = nn.Linear(self.inner_dimension, m, bias=False)
        b_im = nn.Linear(self.inner_dimension, m, bias=False)
        in_std = 1.0 / math.sqrt(2.0 * float(self.inner_dimension))
        nn.init.normal_(b_re.weight, mean=0.0, std=in_std)
        nn.init.normal_(b_im.weight, mean=0.0, std=in_std)
        setattr(self, f"lru_{tag}_b_re", b_re)
        setattr(self, f"lru_{tag}_b_im", b_im)

        c_re = nn.Linear(m, self.dimension, bias=False)
        c_im = nn.Linear(m, self.dimension, bias=False)
        # 零附近小初始化，确保训练初期从冻结 Stage-1 平滑起步
        nn.init.normal_(c_re.weight, mean=0.0, std=1e-3)
        nn.init.normal_(c_im.weight, mean=0.0, std=1e-3)
        setattr(self, f"lru_{tag}_c_re", c_re)
        setattr(self, f"lru_{tag}_c_im", c_im)

    @torch.no_grad()
    def set_clean_input_mean(self, mean_vector: torch.Tensor) -> None:
        """从训练集全量冻结 Stage-1 特征设置精确输入均值。"""
        vec = mean_vector.detach().to(
            device=self.clean_input_mean.device, dtype=torch.float32
        )
        if vec.ndim != 1 or int(vec.numel()) != self.dimension:
            raise ValueError(
                f"clean_input_mean 维度不匹配：期望 [{self.dimension}]，收到 {tuple(vec.shape)}"
            )
        self.clean_input_mean.copy_(vec)
        self.clean_input_mean_ready.fill_(True)

    @torch.no_grad()
    def set_text_cone_axis(self, axis_vector: torch.Tensor) -> None:
        """绑定独立于输入均值的训练集文本语义锥轴（单位向量）。"""
        vec = axis_vector.detach().to(
            device=self.text_cone_axis.device, dtype=torch.float32
        )
        if vec.ndim != 1 or int(vec.numel()) != self.dimension:
            raise ValueError(
                f"text_cone_axis 维度不匹配：期望 [{self.dimension}]，收到 {tuple(vec.shape)}"
            )
        self.text_cone_axis.copy_(F.normalize(vec, dim=-1, eps=1e-12))
        self.text_cone_axis_ready.fill_(True)

    @torch.no_grad()
    def calibrate_stage1_features(
        self,
        z_raw: torch.Tensor,
        h_pre_raw: torch.Tensor | None = None,
        h_bins_proj_raw: torch.Tensor | None = None,
        *,
        recording_ids=None,
        subject_indices=None,
        onset_seconds=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """对冻结 Stage-1 嵌入 z 施加在线因果录音偏移校准，返回 (z_cal, None)。"""
        del h_pre_raw, h_bins_proj_raw
        if self.session_calibration_enabled:
            mu_z = (
                self.clean_input_mean.to(device=z_raw.device)
                if bool(self.clean_input_mean_ready.item())
                else z_raw.float().mean(dim=0)
            )
            z_cal = apply_causal_session_calibration(
                z_raw,
                recording_ids=recording_ids,
                subject_indices=subject_indices,
                onset_seconds=onset_seconds,
                train_mean=mu_z,
                shrinkage_m0=self.session_calibration_m0,
                lag_gap=self.session_calibration_lag_gap,
                alpha=self.session_calibration_alpha,
                renormalize_unit_sphere=True,
            )
            return z_cal, None
        return F.normalize(z_raw, dim=-1), None

    def _compute_signed_fir_weights(self) -> torch.Tensor:
        """计算近邻有符号定分母零汇核权重 w_delta = p_+ - p_-（[H, num_fir_offsets]）。"""
        cat_logits = torch.cat(
            [
                self.pos_logits.float(),
                self.neg_logits.float(),
                self.sink_logits.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        probs = torch.softmax(cat_logits, dim=-1)
        k_n = self.num_fir_offsets
        return probs[..., :k_n] - probs[..., k_n : 2 * k_n]

    def _run_lru_branch(
        self,
        tag: str,
        psi_centered: torch.Tensor,
        mask_f32: torch.Tensor,
        *,
        delay: int,
        reverse: bool,
        target_col_idx: torch.Tensor | None = None,
        win_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        nu_log = getattr(self, f"lru_{tag}_nu_log").float()
        theta = getattr(self, f"lru_{tag}_theta").float()
        b_re = getattr(self, f"lru_{tag}_b_re")
        b_im = getattr(self, f"lru_{tag}_b_im")
        c_re = getattr(self, f"lru_{tag}_c_re")
        c_im = getattr(self, f"lru_{tag}_c_im")

        r = self.lru_r_ceiling * torch.exp(-torch.exp(nu_log.clamp(-10.0, 10.0)))
        r = r.clamp(min=1e-4, max=0.999)
        gamma = torch.sqrt((1.0 - r * r).clamp(min=1e-6))

        psi_f32 = psi_centered.float()
        u_re = F.linear(psi_f32, b_re.weight.float()) * gamma.view(1, 1, -1)
        u_im = F.linear(psi_f32, b_im.weight.float()) * gamma.view(1, 1, -1)
        # 严格清零填充位，保证后向 LRU 输出与右侧填充长度零相关
        u_re = u_re * mask_f32
        u_im = u_im * mask_f32

        h_re, h_im = _complex_diagonal_lru_scan(
            u_re,
            u_im,
            r,
            theta,
            delay=delay,
            reverse=reverse,
            chunk_size=self.lru_chunk_size,
        )
        if target_col_idx is not None and win_idx is not None:
            h_re = h_re[win_idx, target_col_idx]
            h_im = h_im[win_idx, target_col_idx]

        # Re((C_re + i C_im)(h_re + i h_im)) = C_re h_re - C_im h_im
        out = F.linear(h_re, c_re.weight.float()) - F.linear(
            h_im, c_im.weight.float()
        )
        return out

    def _cone_preserving_readout(
        self,
        z_base: torch.Tensor,
        g_raw: torch.Tensor,
        fallback_axis: torch.Tensor,
    ) -> torch.Tensor:
        """在保持单窗在文本锥轴投影 c_i = z_i^T u_0 不变的正交球面上做软有界残差更新。"""
        z_f = F.normalize(z_base.float(), dim=-1)
        if bool(self.text_cone_axis_ready.item()):
            u0 = self.text_cone_axis.to(device=z_f.device, dtype=torch.float32)
            while u0.ndim < z_f.ndim:
                u0 = u0.unsqueeze(0)
        else:
            u0 = F.normalize(fallback_axis.float(), dim=-1)
        c = (z_f * u0).sum(dim=-1, keepdim=True).clamp(-0.999999, 0.999999)
        z_perp = z_f - c * u0

        g_f = g_raw.float()
        g_perp = g_f - (g_f * u0).sum(dim=-1, keepdim=True) * u0
        g_norm = g_perp.norm(p=2, dim=-1, keepdim=True)
        alpha = float(self.residual_max_norm)
        delta_perp = (
            alpha * torch.tanh(g_norm / max(alpha, 1e-6)) / (g_norm + 1e-6)
        ) * g_perp

        q_perp = F.normalize(z_perp + delta_perp, dim=-1)
        r_perp = torch.sqrt((1.0 - c * c).clamp(min=0.0))
        y_f = c * u0 + r_perp * q_perp
        return F.normalize(y_f, dim=-1).to(dtype=z_base.dtype)

    def forward_padded(
        self,
        padded: torch.Tensor,
        mask: torch.Tensor,
        *,
        causal_override: bool | None = None,
        target_col_idx: torch.Tensor | None = None,
        target_group_idx: torch.Tensor | None = None,
        num_branches: int = 1,
        synchronize_dropout_rng: bool = True,
        shared_dropout_fn=None,
    ) -> torch.Tensor:
        """在 [B_tot, L, D] 填充张量上执行近邻有符号 FIR + 远场复数对角 LRU 前向。"""
        bsz, max_len, dim = padded.shape
        work_dtype = (
            torch.get_autocast_dtype("cuda")
            if (padded.is_cuda and torch.is_autocast_enabled())
            else padded.dtype
        )
        use_causal = (
            self.causal_attention
            if causal_override is None
            else bool(causal_override)
        )
        valid_flat_idx = mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        n_valid = int(valid_flat_idx.numel())
        if n_valid == 0:
            if target_col_idx is not None:
                win_idx = (
                    target_group_idx
                    if target_group_idx is not None
                    else torch.arange(bsz, device=padded.device, dtype=torch.long)
                )
                return padded[win_idx, target_col_idx]
            return padded

        eff_branches = (
            int(num_branches)
            if (int(num_branches) > 1 and bsz % int(num_branches) == 0)
            else 1
        )
        g_per_branch = bsz // eff_branches

        # 1. 输入中心化
        padded_f32 = padded.float()
        mask_f32 = mask.unsqueeze(-1).float()
        if self.training and not bool(self.clean_input_mean_ready.item()):
            with torch.no_grad():
                b0_mask = mask_f32[:g_per_branch]
                b0_cnt = b0_mask.sum().clamp(min=1.0)
                b0_mean = (padded_f32[:g_per_branch] * b0_mask).sum(dim=(0, 1)) / b0_cnt
                self.clean_input_mean.copy_(b0_mean)
                self.clean_input_mean_ready.fill_(True)

        if eff_branches == 1 or not self.training:
            mu_per_row = self.clean_input_mean.view(1, 1, dim)
        else:
            with torch.no_grad():
                br_pad = padded_f32.view(eff_branches, g_per_branch, max_len, dim)
                br_msk = mask_f32.view(eff_branches, g_per_branch, max_len, 1)
                br_cnt = br_msk.sum(dim=(1, 2)).clamp(min=1.0)
                br_means = (br_pad * br_msk).sum(dim=(1, 2)) / br_cnt
                if bool(self.clean_input_mean_ready.item()):
                    br_means[0] = self.clean_input_mean
                mu_per_row = (
                    br_means[:, None, None, :]
                    .expand(eff_branches, g_per_branch, 1, dim)
                    .reshape(bsz, 1, dim)
                )

        zc_all = ((padded_f32 - mu_per_row) * mask_f32).to(dtype=work_dtype)
        zc_valid = zc_all.reshape(bsz * max_len, dim).index_select(0, valid_flat_idx)

        # 2. 纯词内一元显著性门控与值映射
        gates = torch.sigmoid(self.gate_proj(zc_valid))  # [N_valid, H]
        vals = self.value_proj(zc_valid).view(
            n_valid, self.heads, self.head_dimension
        )
        psi_valid = (gates.unsqueeze(-1) * vals).reshape(
            n_valid, self.inner_dimension
        )
        psi_padded = zc_valid.new_zeros((bsz * max_len, self.inner_dimension))
        psi_padded.index_copy_(0, valid_flat_idx, psi_valid)
        psi_padded = psi_padded.view(bsz, max_len, self.inner_dimension)

        # 3. 句外（LOSO）均值中心化与推理期 EMA 统计
        if self.training:
            psi_br = psi_padded.float().view(
                eff_branches, g_per_branch, max_len, self.inner_dimension
            )
            msk_br = mask_f32.view(eff_branches, g_per_branch, max_len, 1)
            grp_sum = (psi_br * msk_br).sum(dim=2)
            grp_cnt = msk_br.sum(dim=2)
            br_sum = grp_sum.sum(dim=1, keepdim=True)
            br_cnt = grp_cnt.sum(dim=1, keepdim=True)
            with torch.no_grad():
                clean_cnt = float(br_cnt[0, 0, 0].item())
                if clean_cnt > 0.0:
                    clean_batch_mean = br_sum[0, 0] / clean_cnt
                    if not bool(self.psi_clean_ema_ready.item()):
                        self.psi_clean_ema.copy_(clean_batch_mean)
                        self.psi_clean_ema_ready.fill_(True)
                    else:
                        self.psi_clean_ema.lerp_(
                            clean_batch_mean, float(self.ema_momentum)
                        )
            other_cnt = br_cnt - grp_cnt
            fallback_mean = self.psi_clean_ema.view(1, 1, self.inner_dimension)
            loso_mean = torch.where(
                other_cnt > 0.5,
                (br_sum - grp_sum) / other_cnt.clamp(min=1.0),
                fallback_mean.expand_as(grp_sum),
            )
            psi_centered = (
                (psi_br - loso_mean.unsqueeze(2)) * msk_br
            ).reshape(bsz, max_len, self.inner_dimension).to(dtype=work_dtype)
        else:
            psi_centered = (
                (psi_padded.float() - self.psi_clean_ema.view(1, 1, -1))
                * mask_f32
            ).to(dtype=work_dtype)

        if shared_dropout_fn is not None:
            psi_centered = shared_dropout_fn(
                psi_centered,
                self.dropout,
                num_branches=eff_branches,
                synchronize_dropout_rng=synchronize_dropout_rng,
            )
        else:
            psi_centered = self.dropout(psi_centered)
        psi_centered = psi_centered * mask.unsqueeze(-1).to(dtype=psi_centered.dtype)

        # 4. 近邻有限有符号零汇 FIR 分支（[-fir_left_radius, +fir_right_radius]）
        w_fir = self._compute_signed_fir_weights().to(dtype=work_dtype)  # [H, K_fir]
        pos_k = torch.arange(max_len, device=padded.device, dtype=torch.long)

        if target_col_idx is not None:
            win_idx = (
                target_group_idx
                if target_group_idx is not None
                else torch.arange(bsz, device=padded.device, dtype=torch.long)
            )
            rel_q = pos_k.unsqueeze(0) - target_col_idx.unsqueeze(1)  # [Q, L]
            in_fir_q = (rel_q >= -self.fir_left_radius) & (
                rel_q <= self.fir_right_radius
            )
            if use_causal:
                in_fir_q = in_fir_q & (rel_q <= 0)
            fir_idx_q = (rel_q + self.fir_left_radius).clamp(
                0, self.num_fir_offsets - 1
            )
            key_valid_q = mask[win_idx].unsqueeze(1) & in_fir_q.unsqueeze(1)
            attn_q = w_fir[:, fir_idx_q].permute(1, 0, 2) * key_valid_q.to(
                dtype=work_dtype
            )
            psi_q = psi_centered[win_idx].view(
                int(win_idx.shape[0]), max_len, self.heads, self.head_dimension
            )
            ctx_fir_q = torch.einsum("qhl,qlhd->qhd", attn_q, psi_q).reshape(
                int(win_idx.shape[0]), self.inner_dimension
            )
            g_raw = self.out_proj(ctx_fir_q).float()

            # 5. 远场复数对角 LRU 分支（正交接管 |Δ| >= fir_radius + 1）
            if self.lru_enabled:
                g_raw = g_raw + self._run_lru_branch(
                    "fwd",
                    psi_centered,
                    mask_f32,
                    delay=self.fir_left_radius + 1,
                    reverse=False,
                    target_col_idx=target_col_idx,
                    win_idx=win_idx,
                )
                if self.bidirectional_lru and not use_causal:
                    g_raw = g_raw + self._run_lru_branch(
                        "bwd",
                        psi_centered,
                        mask_f32,
                        delay=self.fir_right_radius + 1,
                        reverse=True,
                        target_col_idx=target_col_idx,
                        win_idx=win_idx,
                    )

            z_base = padded[win_idx, target_col_idx]
            u0_q = (
                self.clean_input_mean.unsqueeze(0)
                if (eff_branches == 1 or not self.training)
                else mu_per_row.squeeze(1)[win_idx]
            )
            return self._cone_preserving_readout(z_base, g_raw, u0_q)

        # 全序列向量化近邻 FIR（O(L * K_fir) 滑窗切片，支持任意长录音而无 O(L^2) 显存爆炸）
        psi_heads = psi_centered.view(
            bsz, max_len, self.heads, self.head_dimension
        )
        ctx_fir_full = psi_heads.new_zeros(
            (bsz, max_len, self.heads, self.head_dimension)
        )
        for k_i, rel_delta in enumerate(
            range(-self.fir_left_radius, self.fir_right_radius + 1)
        ):
            if use_causal and rel_delta > 0:
                continue
            w_k = w_fir[:, k_i].view(1, 1, self.heads, 1)
            if rel_delta == 0:
                ctx_fir_full = ctx_fir_full + w_k * psi_heads
            elif rel_delta < 0:
                shift = -rel_delta
                if shift < max_len:
                    ctx_fir_full[:, shift:, :, :] = (
                        ctx_fir_full[:, shift:, :, :]
                        + w_k * psi_heads[:, :-shift, :, :]
                    )
            else:
                shift = rel_delta
                if shift < max_len:
                    ctx_fir_full[:, :-shift, :, :] = (
                        ctx_fir_full[:, :-shift, :, :]
                        + w_k * psi_heads[:, shift:, :, :]
                    )
        g_raw_full = self.out_proj(
            ctx_fir_full.reshape(bsz, max_len, self.inner_dimension)
        ).float()

        # 5. 远场复数对角 LRU 分支
        if self.lru_enabled:
            g_raw_full = g_raw_full + self._run_lru_branch(
                "fwd",
                psi_centered,
                mask_f32,
                delay=self.fir_left_radius + 1,
                reverse=False,
            )
            if self.bidirectional_lru and not use_causal:
                g_raw_full = g_raw_full + self._run_lru_branch(
                    "bwd",
                    psi_centered,
                    mask_f32,
                    delay=self.fir_right_radius + 1,
                    reverse=True,
                )

        y_full = self._cone_preserving_readout(padded, g_raw_full, mu_per_row)
        return y_full * mask.unsqueeze(-1).to(dtype=y_full.dtype)

    def forward(
        self,
        features: torch.Tensor,
        group_indices: torch.Tensor,
        event_times: torch.Tensor | None = None,
        causal_override: bool | None = None,
    ) -> torch.Tensor:
        del event_times
        if group_indices is None:
            raise ValueError("group_indices is required by the context transformer.")
        group_values = group_indices.detach().cpu().tolist()
        groups: dict[int, list[int]] = {}
        for row_index, group in enumerate(group_values):
            groups.setdefault(int(group), []).append(row_index)
        max_length = max((len(g) for g in groups.values()), default=1)
        padded = features.new_zeros((len(groups), max_length, features.shape[-1]))
        mask = torch.zeros(
            (len(groups), max_length), device=features.device, dtype=torch.bool
        )
        ordered_indices: list[torch.Tensor] = []
        for group_index, indices in enumerate(groups.values()):
            idx_t = torch.as_tensor(
                indices, device=features.device, dtype=torch.long
            )
            g_len = len(indices)
            padded[group_index, :g_len] = features.index_select(0, idx_t)
            mask[group_index, :g_len] = True
            ordered_indices.append(idx_t)
        encoded = self.forward_padded(
            padded,
            mask,
            causal_override=causal_override,
            num_branches=1,
            synchronize_dropout_rng=False,
        )
        output = torch.empty_like(features)
        for group_index, idx_t in enumerate(ordered_indices):
            output[idx_t] = encoded[group_index, : len(idx_t)]
        return output
