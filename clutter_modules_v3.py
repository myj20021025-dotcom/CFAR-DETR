"""CFAR-DETR: Three-Stage Clutter-Suppression Modules for Lightweight UAV Small Object Detection.

Three tightly coupled stages sharing one identifiable clutter statistic:
  1. SACSN   - Scene-Adaptive Clutter Subspace Nulling
               Coarse-pooled scene clutter basis + unique positive-diagonal QR
               + subspace-intrinsic filtering in R^r + Pythagorean SCR identity.
  2. SCR-HRF - SCR-Gated High-Resolution Residual Carrier & Pyramid Fusion
               Clutter-nulled S2 (stride-4) PixelUnshuffle carrier into P3
               + shared-SCR evidence amplification & FPN/PAN transport gating.
  3. TM-CFAR - Scale-Matched Trimmed-Mean Annular CFAR Calibration
               Probability-domain square-law energy + Winsorized target censoring
               + stride-matched annular windows + zero-floor logit calibration.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_act(act: str = 'silu') -> nn.Module:
    act = (act or 'silu').lower()
    if act == 'silu':
        return nn.SiLU(inplace=True)
    if act == 'relu':
        return nn.ReLU(inplace=True)
    if act == 'gelu':
        return nn.GELU()
    return nn.Identity()


def _positive_qr(mat: torch.Tensor) -> torch.Tensor:
    """Unique reduced QR with positive diagonal on R for smooth gradients.

    mat: (B, C, r) or (C, r) -> returns orthonormal Q of same shape (computed in fp32 for AMP safety).
    """
    q, r = torch.linalg.qr(mat.float(), mode='reduced')
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    sign = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return q * sign.unsqueeze(-2)


class SACSN(nn.Module):
    """Module 1: Scene-Adaptive Clutter Subspace Nulling.

    Complexity: O(C * r * H * W) instead of O(5 * C^2 * H * W),
    eliminating the 96.9% nullspace parameter waste of dense C->5C->C bottlenecks.
    """

    def __init__(
        self,
        channels: int,
        rank: int = 8,
        grid_size: int = 4,
        dw_kernel: int = 5,
        adaptive: bool = True,
        hard_proj: bool = False,
        act: str = 'silu',
        eps: float = 1e-4,
    ):
        super().__init__()
        self.channels = channels
        self.rank = rank
        self.grid_size = grid_size
        self.adaptive = adaptive
        self.hard_proj = hard_proj
        self.eps = eps

        # Base clutter dictionary D_0 in R^{C x r} (orthogonally initialized for full-rank QR at step 0)
        self.base_dict = nn.Parameter(torch.empty(channels, rank))
        nn.init.orthogonal_(self.base_dict)

        if adaptive:
            # Coarse-support scene adaptation from G x G pooled background tokens
            self.scene_proj = nn.Linear(grid_size * grid_size, rank, bias=False)
            nn.init.normal_(self.scene_proj.weight, std=0.02)
            self.tau_d = nn.Parameter(torch.tensor(0.1))

        if not hard_proj:
            # Subspace-intrinsic spatial-channel filter Phi_r: R^r -> R^r
            bn2 = nn.BatchNorm2d(rank)
            nn.init.zeros_(bn2.weight)
            nn.init.zeros_(bn2.bias)
            self.subspace_filter = nn.Sequential(
                nn.Conv2d(
                    rank, rank, kernel_size=dw_kernel,
                    padding=dw_kernel // 2, groups=rank, bias=False,
                ),
                nn.BatchNorm2d(rank),
                _get_act(act),
                nn.Conv2d(rank, rank, kernel_size=1, bias=False),
                bn2,
            )
            # softplus(-2.25) ~= 0.100 (strictly non-negative clutter subtraction)
            self.raw_gamma = nn.Parameter(torch.tensor(-2.25))

    def forward(self, x: torch.Tensor):
        """x: (B, C, H, W) -> returns (y_clean, rho_scr) where rho_scr is (B, 1, H, W)."""
        orig_dtype = x.dtype
        with torch.cuda.amp.autocast(enabled=False):
            x32 = x.float()
            if self.adaptive:
                pooled = F.adaptive_avg_pool2d(x32, (self.grid_size, self.grid_size))
                pooled_flat = F.normalize(pooled.flatten(2), p=2, dim=-1, eps=1e-6)  # (B, C, G^2)
                delta_d = F.linear(pooled_flat, self.scene_proj.weight.float())      # (B, C, r)
                d_mat = self.base_dict.float().unsqueeze(0) + self.tau_d.float() * delta_d
                q = _positive_qr(d_mat)                                              # (B, C, r)
                z = torch.einsum('bcr,bchw->brhw', q, x32)                           # (B, r, H, W)
            else:
                q = _positive_qr(self.base_dict)                                     # (C, r)
                z = torch.einsum('cr,bchw->brhw', q, x32)                            # (B, r, H, W)

            # Pythagorean SCR identity: ||X_par||^2 = ||Z||^2, ||X_perp||^2 = (||X||^2 - ||Z||^2)_+
            e_tot = x32.pow(2).sum(dim=1, keepdim=True)
            e_par = z.pow(2).sum(dim=1, keepdim=True)
            e_perp = (e_tot - e_par).clamp(min=0.0)
            rho = torch.log((e_perp + self.eps) / (e_par + self.eps))

            if self.hard_proj:
                par = (
                    torch.einsum('bcr,brhw->bchw', q, z)
                    if self.adaptive else torch.einsum('cr,brhw->bchw', q, z)
                )
                y = x32 - par
            else:
                z_filt = self.subspace_filter(z)
                cancel = (
                    torch.einsum('bcr,brhw->bchw', q, z_filt)
                    if self.adaptive else torch.einsum('cr,brhw->bchw', q, z_filt)
                )
                gamma = F.softplus(self.raw_gamma.float())
                y = x32 - gamma * cancel

        return y.to(orig_dtype), rho.to(orig_dtype)


class S2ResidualCarrier(nn.Module):
    """High-Resolution Clutter-Nulled S2 (stride 4) -> P3 (stride 8) Carrier in SCR-HRF.

    Cleans S2 via SACSN, gates by stride-4 SCR rho_2 (or optional ungated/blurpool controls),
    losslessly folds 2x2 sub-cell phases via PixelUnshuffle(2), and injects into P3.
    """

    def __init__(
        self,
        s2_channels: int = 64,
        p3_channels: int = 256,
        rank: int = 8,
        use_scr_gate: bool = True,
        mode: str = 'sacsn_scr',
        act: str = 'silu',
    ):
        super().__init__()
        assert mode in ('sacsn_scr', 'ungated_spd', 'blurpool')
        self.mode = mode
        self.use_scr_gate = use_scr_gate

        if mode == 'sacsn_scr':
            self.s2_sacsn = SACSN(s2_channels, rank=rank, act=act)
            if use_scr_gate:
                self.a2 = nn.Parameter(torch.tensor(1.0))
                self.b2 = nn.Parameter(torch.tensor(-0.5))
            self.unshuffle = nn.PixelUnshuffle(2)
            folded_ch = s2_channels * 4
            self.proj = nn.Sequential(
                nn.Conv2d(folded_ch, p3_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(p3_channels),
                _get_act(act),
            )
        elif mode == 'ungated_spd':
            self.unshuffle = nn.PixelUnshuffle(2)
            folded_ch = s2_channels * 4
            self.proj = nn.Sequential(
                nn.Conv2d(folded_ch, p3_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(p3_channels),
                _get_act(act),
            )
        elif mode == 'blurpool':
            k1d = torch.tensor([1.0, 2.0, 1.0])
            k2d = (k1d[:, None] * k1d[None, :]) / 16.0
            self.register_buffer('blur_kernel', k2d[None, None, :, :].repeat(s2_channels, 1, 1, 1))
            self.proj = nn.Sequential(
                nn.Conv2d(s2_channels, p3_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(p3_channels),
                _get_act(act),
            )

        self.raw_beta = nn.Parameter(torch.tensor(0.1))

    def forward(self, p3: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        if self.mode == 'sacsn_scr':
            y2, rho2 = self.s2_sacsn(s2)
            if self.use_scr_gate:
                y2 = y2 * torch.sigmoid(self.a2 * rho2 + self.b2)
            folded = self.unshuffle(y2)
            if folded.shape[-2:] != p3.shape[-2:]:
                folded = F.interpolate(folded, size=p3.shape[-2:], mode='bilinear', align_corners=False)
            inj = self.proj(folded)
        elif self.mode == 'ungated_spd':
            folded = self.unshuffle(s2)
            if folded.shape[-2:] != p3.shape[-2:]:
                folded = F.interpolate(folded, size=p3.shape[-2:], mode='bilinear', align_corners=False)
            inj = self.proj(folded)
        else:
            blurred = F.conv2d(s2, self.blur_kernel, stride=2, padding=1, groups=s2.shape[1])
            if blurred.shape[-2:] != p3.shape[-2:]:
                blurred = F.interpolate(blurred, size=p3.shape[-2:], mode='bilinear', align_corners=False)
            inj = self.proj(blurred)

        return p3 + torch.tanh(self.raw_beta) * inj


class SCREvidenceModulator(nn.Module):
    """Evidence amplification & cross-scale fusion gating inside SCR-HRF."""

    def __init__(self, num_levels: int = 3, mode: str = 'scr'):
        super().__init__()
        assert mode in ('scr', 'content')
        self.mode = mode
        self.num_levels = num_levels

        # Local evidence smoothing per pyramid level (3 x 10 + 3 = 33 params)
        self.ev_smooth = nn.ModuleList([
            nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=True)
            for _ in range(num_levels)
        ])
        for conv in self.ev_smooth:
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)
        self.ev_alpha = nn.Parameter(torch.full((num_levels,), 0.1))

        # Cross-scale transport gates: 2 FPN + 2 PAN gates (4 x 3 = 12 params in scr mode)
        num_trans = num_levels - 1
        self.fpn_a = nn.Parameter(torch.ones(num_trans))
        self.fpn_b = nn.Parameter(torch.zeros(num_trans))
        self.fpn_eta = nn.Parameter(torch.full((num_trans,), 0.1))

        self.pan_a = nn.Parameter(torch.ones(num_trans))
        self.pan_b = nn.Parameter(torch.zeros(num_trans))
        self.pan_eta = nn.Parameter(torch.full((num_trans,), 0.1))

        if mode == 'content':
            self.fpn_est = nn.ModuleList([nn.Conv2d(1, 1, 3, padding=1) for _ in range(num_trans)])
            self.pan_est = nn.ModuleList([nn.Conv2d(1, 1, 3, padding=1) for _ in range(num_trans)])
            for m in list(self.fpn_est) + list(self.pan_est):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def amplify(self, level_idx: int, feat: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
        g = 1.0 + self.ev_alpha[level_idx] * torch.tanh(self.ev_smooth[level_idx](rho))
        return feat * g

    def gate_fpn(self, idx: int, trans_feat: torch.Tensor, rho_dst: torch.Tensor = None) -> torch.Tensor:
        if self.mode == 'content':
            sig = self.fpn_est[idx](trans_feat.mean(dim=1, keepdim=True))
        else:
            if rho_dst is None:
                return trans_feat
            sig = (
                F.interpolate(rho_dst, size=trans_feat.shape[-2:], mode='bilinear', align_corners=False)
                if rho_dst.shape[-2:] != trans_feat.shape[-2:] else rho_dst
            )
        g = 1.0 + self.fpn_eta[idx] * torch.tanh(self.fpn_a[idx] * sig + self.fpn_b[idx])
        return trans_feat * g

    def gate_pan(self, idx: int, trans_feat: torch.Tensor, rho_src: torch.Tensor = None) -> torch.Tensor:
        if self.mode == 'content':
            sig = self.pan_est[idx](trans_feat.mean(dim=1, keepdim=True))
        else:
            if rho_src is None:
                return trans_feat
            sig = (
                F.interpolate(rho_src, size=trans_feat.shape[-2:], mode='bilinear', align_corners=False)
                if rho_src.shape[-2:] != trans_feat.shape[-2:] else rho_src
            )
        g = 1.0 + self.pan_eta[idx] * torch.tanh(self.pan_a[idx] * sig + self.pan_b[idx])
        return trans_feat * g


class TMCFAR(nn.Module):
    """Module 3: Scale-Matched Trimmed-Mean Annular CFAR Calibration.

    Operates on non-negative square-law/logistic probability energy e = sigmoid(max_c logit),
    applies Winsorized target censoring to eliminate Rohling's multi-target masking in crowds,
    uses stride-matched annular windows [(13,5), (9,3), (5,3)], and subtracts excess clutter
    above background floor tau_0 with zero global VFL bias shift.
    """

    def __init__(
        self,
        windows=((13, 5), (9, 3), (5, 3)),
        censor_delta: float = 0.15,
        tau_0: float = 0.01,
        use_trim: bool = True,
        use_std: bool = True,
    ):
        super().__init__()
        self.windows = list(windows)
        self.censor_delta = censor_delta
        self.tau_0 = tau_0
        self.use_trim = use_trim
        self.use_std = use_std

        num_levels = len(self.windows)
        self.raw_lambda = nn.Parameter(torch.full((num_levels,), -1.8))  # softplus -> ~0.15
        self.raw_k = nn.Parameter(torch.full((num_levels,), 0.5413))     # softplus -> ~1.00

    @staticmethod
    def _annular_stats(e: torch.Tensor, w: int, g: int, use_std: bool = True):
        pad_w, pad_g = w // 2, g // 2
        ones = torch.ones_like(e)
        outer_sum = F.avg_pool2d(e, w, 1, pad_w, count_include_pad=True) * (w * w)
        guard_sum = F.avg_pool2d(e, g, 1, pad_g, count_include_pad=True) * (g * g)
        outer_n = F.avg_pool2d(ones, w, 1, pad_w, count_include_pad=True) * (w * w)
        guard_n = F.avg_pool2d(ones, g, 1, pad_g, count_include_pad=True) * (g * g)
        n = (outer_n - guard_n).clamp(min=1.0)
        mu = (outer_sum - guard_sum) / n
        if not use_std:
            return mu, None
        e2 = e * e
        outer_sq = F.avg_pool2d(e2, w, 1, pad_w, count_include_pad=True) * (w * w)
        guard_sq = F.avg_pool2d(e2, g, 1, pad_g, count_include_pad=True) * (g * g)
        var = ((outer_sq - guard_sq) / n - mu * mu).clamp(min=0.0)
        std = torch.sqrt(var + 1e-4)
        return mu, std

    def forward(self, logits: torch.Tensor, spatial_shapes) -> torch.Tensor:
        orig_dtype = logits.dtype
        with torch.cuda.amp.autocast(enabled=False):
            logits32 = logits.float()
            lam = F.softplus(self.raw_lambda.float())
            k = F.softplus(self.raw_k.float())
            outs = []
            offset = 0
            for li, (h, w_sp) in enumerate(spatial_shapes):
                n = h * w_sp
                lvl = logits32[:, offset:offset + n, :]
                offset += n
                b, _, nc = lvl.shape

                w_win, g_win = self.windows[min(li, len(self.windows) - 1)]
                # Clamp window if feature map is unusually tiny
                while w_win >= min(h, w_sp) and w_win > g_win + 2:
                    w_win -= 2

                spatial_max = lvl.max(dim=-1).values.reshape(b, 1, h, w_sp)
                energy = torch.sigmoid(spatial_max)  # (B, 1, H, W) in (0, 1)

                if self.use_trim:
                    coarse_bg = F.avg_pool2d(
                        energy.detach(), w_win, 1, w_win // 2, count_include_pad=False
                    )
                    energy_ref = torch.minimum(energy, coarse_bg + self.censor_delta)
                else:
                    energy_ref = energy

                mu, std = self._annular_stats(energy_ref, w_win, g_win, use_std=self.use_std)
                thresh = mu if std is None else (mu + k[li] * std)
                excess = F.relu(thresh - self.tau_0)
                calib = (lam[li] * excess).reshape(b, n, 1)
                outs.append(lvl - calib)

            out32 = torch.cat(outs, dim=1)
        return out32.to(orig_dtype)
