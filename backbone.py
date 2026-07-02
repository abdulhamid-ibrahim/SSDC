"""
CSPDarknet-53 Backbone for SSDC.
Outputs C3 (256ch), C4 (512ch), C5 (1024ch) at strides 8, 16, 32.
"""

import torch
import torch.nn as nn


def autopad(k, p=None):
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class ConvBnAct(nn.Module):
    """Standard Conv + BN + SiLU block."""
    def __init__(self, in_ch, out_ch, k=1, s=1, p=None):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, autopad(k, p), bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Standard CSP Bottleneck."""
    def __init__(self, ch, shortcut=True, e=0.5):
        super().__init__()
        hid = int(ch * e)
        self.cv1 = ConvBnAct(ch, hid, 1)
        self.cv2 = ConvBnAct(hid, ch, 3)
        self.add = shortcut

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class CSPStage(nn.Module):
    """CSP stage: splits channels, runs n bottlenecks on one branch, concat."""
    def __init__(self, in_ch, out_ch, n=1, shortcut=True, e=0.5):
        super().__init__()
        hid = int(out_ch * e)
        self.cv1 = ConvBnAct(in_ch, hid, 1)
        self.cv2 = ConvBnAct(in_ch, hid, 1)
        self.cv3 = ConvBnAct(2 * hid, out_ch, 1)
        self.m   = nn.Sequential(*[Bottleneck(hid, shortcut, e=1.0)
                                    for _ in range(n)])

    def forward(self, x):
        return self.cv3(torch.cat([self.m(self.cv1(x)), self.cv2(x)], dim=1))


class CSPDarknet53(nn.Module):
    """
    CSPDarknet-53 backbone.
    Returns (C3, C4, C5) with channels (256, 512, 1024).
    """
    def __init__(self):
        super().__init__()
        # Stem
        self.stem = ConvBnAct(3, 32, 3)                        # /1  32ch

        # Stage 1 — stride 2 → /2
        self.stage1 = nn.Sequential(
            ConvBnAct(32, 64, 3, 2),
            CSPStage(64, 64, n=1),
        )

        # Stage 2 — stride 2 → /4
        self.stage2 = nn.Sequential(
            ConvBnAct(64, 128, 3, 2),
            CSPStage(128, 128, n=2),
        )

        # Stage 3 — stride 2 → /8  → C3 (256ch)
        self.stage3 = nn.Sequential(
            ConvBnAct(128, 256, 3, 2),
            CSPStage(256, 256, n=8),
        )

        # Stage 4 — stride 2 → /16 → C4 (512ch)
        self.stage4 = nn.Sequential(
            ConvBnAct(256, 512, 3, 2),
            CSPStage(512, 512, n=8),
        )

        # Stage 5 — stride 2 → /32 → C5 (1024ch)
        self.stage5 = nn.Sequential(
            ConvBnAct(512, 1024, 3, 2),
            CSPStage(1024, 1024, n=4),
        )

    def forward(self, x):
        x  = self.stem(x)
        x  = self.stage1(x)
        x  = self.stage2(x)
        c3 = self.stage3(x)   # /8,  256ch
        c4 = self.stage4(c3)  # /16, 512ch
        c5 = self.stage5(c4)  # /32, 1024ch
        return c3, c4, c5


if __name__ == "__main__":
    m = CSPDarknet53()
    x = torch.zeros(1, 3, 640, 640)
    c3, c4, c5 = m(x)
    print(f"C3: {c3.shape}  C4: {c4.shape}  C5: {c5.shape}")
