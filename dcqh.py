"""
DCQH — Dynamic Cross-Query Head detection network.
One DCQH instance per FPN level (P3, P4, P5).

Architecture (from paper Figure 4):
  - Feature Decouple and Concatenate Block (FDC)
  - Dynamic Self-Query Block (DSQ)
  - Dynamic Cross-Query Block (DCQ)
  - Classification Conv Block (CCB)
  - Regression Conv Block (RCB)
  - Auxiliary Regression Conv Block (ARB)

Dynamic receptive field convolution uses dilation offsets 0, 1, 2
(i.e. dilation rates 1, 2, 3 for the three groups).
Kernel generation: Ki,j = σ(W0 * Zi,j)  with SiLU activation.
"""

import torch
import torch.nn as nn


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


class InceptionBlock(nn.Module):
    """Two-branch inception-style block used in CCB, RCB, ARB."""
    def __init__(self, in_ch, out_ch, full_conv=False):
        super().__init__()
        self.branch1 = ConvBnAct(in_ch, out_ch // 2, 1)
        if full_conv:
            # RCB uses full 3x3 + 5x5 (padded to keep spatial dims)
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_ch, out_ch // 2, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch // 2),
                nn.SiLU(),
                nn.Conv2d(out_ch // 2, out_ch // 2, 5, padding=2, bias=False),
                nn.BatchNorm2d(out_ch // 2),
                nn.SiLU(),
            )
        else:
            self.branch2 = ConvBnAct(in_ch, out_ch // 2, 3)
        self.fuse = ConvBnAct(out_ch, out_ch, 1)

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        # Align spatial dims if branch2 changed them
        if b2.shape[-2:] != b1.shape[-2:]:
            b2 = b2[..., :b1.shape[-2], :b1.shape[-1]]
        return self.fuse(torch.cat([b1, b2], dim=1))


# ── Dynamic Receptive Field Convolution ──────────────────────────────────────

class DynamicRFConv(nn.Module):
    """
    Dynamic receptive field convolution.
    Yi,j,k = sum over delta_k of K_i,j * X_i+u,j+v,k

    Three groups with dilation rates 1, 2, 3.
    Kernel generated via: Ki,j = SiLU(W0 * Zi,j)
    """
    def __init__(self, in_ch, out_ch, k=3, n_kernels=2):
        """
        n_kernels=1 for DSQ (single kernel set)
        n_kernels=2 for DCQ (two kernel sets for cls/reg cross-query)
        """
        super().__init__()
        self.n_kernels = n_kernels
        self.out_ch = out_ch

        # Kernel generation modules
        self.kernel_gens = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(in_ch, out_ch),
                nn.SiLU(),
            )
            for _ in range(n_kernels)
        ])

        # Multi-dilation convolutions (dilation 1, 2, 3)
        self.convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_ch, k, padding=d, dilation=d,
                      bias=False)
            for d in [1, 2, 3]
        ])
        self.bns = nn.ModuleList([nn.BatchNorm2d(out_ch) for _ in range(3)])
        self.act = nn.SiLU()

        self.proj = ConvBnAct(out_ch, out_ch, 1)

    def forward(self, x, z=None):
        if z is None:
            z = x
        # Generate kernel weights (scale factors)
        scales = [kg(z).unsqueeze(-1).unsqueeze(-1) for kg in self.kernel_gens]
        scale = sum(scales) / self.n_kernels  # (B, out_ch, 1, 1)

        # Apply dilation branches
        outs = [self.act(self.bns[i](self.convs[i](x))) for i in range(3)]
        fused = (outs[0] + outs[1] + outs[2]) / 3.0
        return self.proj(fused * scale)


# ── Feature Decouple and Concatenate Block ────────────────────────────────────

class FDCBlock(nn.Module):
    """
    Splits input into cls and reg branches via parallel 1x1 convs.
    Input → 1x1 → [branch_cls (1x1), branch_reg (1x1)]
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.cv   = ConvBnAct(in_ch, out_ch, 1)
        self.cls  = ConvBnAct(out_ch, out_ch, 1)
        self.reg  = ConvBnAct(out_ch, out_ch, 1)

    def forward(self, x):
        x = self.cv(x)
        return self.cls(x), self.reg(x)


# ── DSQ and DCQ Blocks ────────────────────────────────────────────────────────

class DSQBlock(nn.Module):
    """Dynamic Self-Query: single kernel set, same input for gen and conv."""
    def __init__(self, ch):
        super().__init__()
        self.drf = DynamicRFConv(ch, ch, n_kernels=1)

    def forward(self, x):
        return self.drf(x, x)


class DCQBlock(nn.Module):
    """Dynamic Cross-Query: two kernel sets, cross-queries cls↔reg."""
    def __init__(self, ch):
        super().__init__()
        self.drf_cls = DynamicRFConv(ch, ch, n_kernels=2)
        self.drf_reg = DynamicRFConv(ch, ch, n_kernels=2)

    def forward(self, cls_feat, reg_feat):
        cls_out = self.drf_cls(cls_feat, reg_feat)
        reg_out = self.drf_reg(reg_feat, cls_feat)
        return cls_out, reg_out


# ── Output Blocks ─────────────────────────────────────────────────────────────

class CCBlock(nn.Module):
    """Classification Conv Block → num_classes output."""
    def __init__(self, in_ch, num_classes):
        super().__init__()
        self.inc = InceptionBlock(in_ch, in_ch)
        self.out = nn.Conv2d(in_ch, num_classes, 1)

    def forward(self, x):
        return self.out(self.inc(x))


class RCBlock(nn.Module):
    """Regression Conv Block → 4 (bbox) + 1 (obj) output."""
    def __init__(self, in_ch):
        super().__init__()
        self.inc = InceptionBlock(in_ch, in_ch, full_conv=True)
        self.out = nn.Conv2d(in_ch, 5, 1)   # 1 obj + 4 bbox

    def forward(self, x):
        return self.out(self.inc(x))


class ARBlock(nn.Module):
    """Auxiliary Regression Conv Block → 1 output."""
    def __init__(self, in_ch):
        super().__init__()
        self.inc = InceptionBlock(in_ch, in_ch)
        self.out = nn.Conv2d(in_ch, 1, 1)

    def forward(self, x):
        return self.out(self.inc(x))


# ── Full DCQH Head (single scale) ────────────────────────────────────────────

class DCQHHead(nn.Module):
    """
    Single-scale DCQH detection head.
    Input:  P_l  (256ch)
    Output: cls  (num_classes, H, W)
             reg  (4, H, W)
             obj  (1, H, W)
             aux  (1, H, W)
    """
    def __init__(self, in_ch=256, num_classes=80):
        super().__init__()
        self.fdc = FDCBlock(in_ch, in_ch)
        self.dsq = DSQBlock(in_ch)
        self.dcq = DCQBlock(in_ch)
        self.ccb = CCBlock(in_ch, num_classes)
        self.rcb = RCBlock(in_ch)
        self.arb = ARBlock(in_ch)

    def forward(self, x):
        cls_f, reg_f = self.fdc(x)
        fused = self.dsq(cls_f + reg_f)
        cls_f2, reg_f2 = self.dcq(cls_f + fused, reg_f + fused)
        cls_out = self.ccb(cls_f2)          # (B, num_classes, H, W)
        reg_raw = self.rcb(reg_f2)          # (B, 5, H, W)
        obj_out = reg_raw[:, :1]            # objectness
        box_out = reg_raw[:, 1:]            # bbox
        aux_out = self.arb(reg_f2)          # auxiliary reg
        return cls_out, obj_out, box_out, aux_out


if __name__ == "__main__":
    head = DCQHHead(256, 80)
    p3 = torch.zeros(1, 256, 80, 80)
    cls_, obj_, box_, aux_ = head(p3)
    print(f"cls: {cls_.shape}  obj: {obj_.shape}  "
          f"box: {box_.shape}  aux: {aux_.shape}")
