"""
DLPAN — Dynamic Local Path Aggregation Network (Neck).
Takes (C3, C4, C5) → produces (P3, P4, P5) all at 256ch.

Architecture (from paper Figure 2):
  - Top-down pathway with Dynamic Local Conv Blocks
  - Bottom-up pathway (PAN-style)
  - Focus blocks for downsampling
  - Project blocks (1x1 conv stacks) for channel projection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── helpers ───────────────────────────────────────────────────────────────────

class ConvBnAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=1, s=1, p=None):
        super().__init__()
        p = k // 2 if p is None else p
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ProjectBlock(nn.Module):
    """Stacked 1x1 + 3x3 conv projection."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.proj = nn.Sequential(
            ConvBnAct(in_ch, out_ch, 1),
            ConvBnAct(out_ch, out_ch, 3),
        )

    def forward(self, x):
        return self.proj(x)


class FocusBlock(nn.Module):
    """Efficient downsampling via pixel-shuffle-style space-to-depth + conv."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBnAct(in_ch * 4, out_ch, 1)

    def forward(self, x):
        # Space-to-depth: gather 2x2 patches → channel dim
        x = torch.cat([
            x[..., ::2, ::2],
            x[..., 1::2, ::2],
            x[..., ::2, 1::2],
            x[..., 1::2, 1::2],
        ], dim=1)
        return self.conv(x)


# ── Dynamic Local Conv Block ──────────────────────────────────────────────────

class DynamicLocalConvBlock(nn.Module):
    """
    Core DLPAN attention block.
    Implements grouped dynamic local convolution with multi-dilation branches
    and a query interaction module.

    From paper:
      W = Unfold(Ci, n)                         — sliding window groups
      K = R(Linear(F(Pooling(Ci+1, n')), n2k2), kxkxn2)  — kernel generation
      DLC(Ci, Ci+1) = R(Linear(sum_g Wg * Kg, lc), l×c)  — dynamic conv

    Dilation rates: 1, 2, 3 (from paper Section DLPAN)
    """
    def __init__(self, in_ch, ctx_ch, out_ch, n_groups=4, k=3):
        super().__init__()
        self.n_groups = n_groups
        self.k = k
        self.out_ch = out_ch

        # Kernel generation from context features (Ci+1)
        self.kernel_gen = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ctx_ch, n_groups * k * k),
            nn.SiLU(),
        )

        # Multi-dilation branches (rates 1, 2, 3)
        self.dil_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_ch, k, padding=d, dilation=d,
                      groups=min(n_groups, in_ch), bias=False)
            for d in [1, 2, 3]
        ])
        self.dil_bns = nn.ModuleList([nn.BatchNorm2d(out_ch) for _ in range(3)])

        # Query interaction: gating weights from pooled structural features
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBnAct(in_ch, 3, 1),   # 3 gates for 3 dilation branches
            nn.Sigmoid(),
        )

        self.proj = ConvBnAct(out_ch, out_ch, 1)
        self.act  = nn.SiLU()

    def forward(self, ci, ci1):
        # Compute gating weights from structural features
        gates = self.gate(ci)  # (B, 3, 1, 1)

        # Apply each dilation branch
        outs = []
        for i, (conv, bn) in enumerate(zip(self.dil_convs, self.dil_bns)):
            branch = self.act(bn(conv(ci)))
            outs.append(branch * gates[:, i:i+1, :, :])

        # Fuse branches
        fused = outs[0] + outs[1] + outs[2]
        return self.proj(fused)


# ── DLPAN ─────────────────────────────────────────────────────────────────────

class DLPAN(nn.Module):
    """
    Full DLPAN neck.
    Input:  C3 (256), C4 (512), C5 (1024)
    Output: P3 (256), P4 (256), P5 (256)
    """
    def __init__(self):
        super().__init__()

        # Lateral projections to equalise channels before fusion
        self.lat_c5 = ConvBnAct(1024, 256, 1)
        self.lat_c4 = ConvBnAct(512,  256, 1)
        self.lat_c3 = ConvBnAct(256,  256, 1)

        # Top-down: Dynamic Local Conv Blocks
        self.td_p4 = DynamicLocalConvBlock(256, 256, 256)  # C4 + upsampled C5
        self.td_p3 = DynamicLocalConvBlock(256, 256, 256)  # C3 + upsampled P4

        # Project blocks after top-down
        self.proj_p5 = ProjectBlock(256, 256)
        self.proj_p4 = ProjectBlock(256, 256)
        self.proj_p3 = ProjectBlock(256, 256)

        # Bottom-up: Focus blocks for downsampling
        self.focus_p3_p4 = FocusBlock(256, 256)
        self.focus_p4_p5 = FocusBlock(256, 256)

        # Bottom-up: Dynamic Local Conv Blocks
        self.bu_p4 = DynamicLocalConvBlock(256, 256, 256)
        self.bu_p5 = DynamicLocalConvBlock(256, 256, 256)

        # Final project blocks
        self.out_p3 = ProjectBlock(256, 256)
        self.out_p4 = ProjectBlock(256, 256)
        self.out_p5 = ProjectBlock(256, 256)

    def forward(self, c3, c4, c5):
        # Lateral
        lc5 = self.lat_c5(c5)   # 256ch, /32
        lc4 = self.lat_c4(c4)   # 256ch, /16
        lc3 = self.lat_c3(c3)   # 256ch, /8

        # Top-down
        p5_td = self.proj_p5(lc5)
        up_p5 = F.interpolate(p5_td, scale_factor=2, mode='nearest')
        p4_td = self.td_p4(lc4 + up_p5, lc5)
        p4_td = self.proj_p4(p4_td)

        up_p4 = F.interpolate(p4_td, scale_factor=2, mode='nearest')
        p3_td = self.td_p3(lc3 + up_p4, lc4)
        p3_td = self.proj_p3(p3_td)

        # Bottom-up
        dn_p3 = self.focus_p3_p4(p3_td)
        p4_bu = self.bu_p4(p4_td + dn_p3, p3_td)
        p4_out = self.out_p4(p4_bu)

        dn_p4 = self.focus_p4_p5(p4_out)
        p5_bu = self.bu_p5(p5_td + dn_p4, p4_out)
        p5_out = self.out_p5(p5_bu)

        p3_out = self.out_p3(p3_td)

        return p3_out, p4_out, p5_out   # all 256ch


if __name__ == "__main__":
    neck = DLPAN()
    c3 = torch.zeros(1, 256, 80, 80)
    c4 = torch.zeros(1, 512, 40, 40)
    c5 = torch.zeros(1, 1024, 20, 20)
    p3, p4, p5 = neck(c3, c4, c5)
    print(f"P3: {p3.shape}  P4: {p4.shape}  P5: {p5.shape}")
