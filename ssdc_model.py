"""
SSDC — Structure-Specific Dynamic Convolution detector.
Backbone: CSPDarknet-53
Neck:     DLPAN
Head:     DCQH (one per FPN level)

Run this file directly to get GFLOPs and parameter count.
"""

import torch
import torch.nn as nn
from thop import profile, clever_format

from backbone import CSPDarknet53
from dlpan    import DLPAN
from dcqh     import DCQHHead


class SSDC(nn.Module):
    def __init__(self, num_classes=80):
        super().__init__()
        self.backbone = CSPDarknet53()
        self.neck     = DLPAN()
        # Three detection heads, one per FPN level
        self.head_p3  = DCQHHead(256, num_classes)
        self.head_p4  = DCQHHead(256, num_classes)
        self.head_p5  = DCQHHead(256, num_classes)

    def forward(self, x):
        c3, c4, c5 = self.backbone(x)
        p3, p4, p5 = self.neck(c3, c4, c5)
        out_p3 = self.head_p3(p3)
        out_p4 = self.head_p4(p4)
        out_p5 = self.head_p5(p5)
        return out_p3, out_p4, out_p5


def count_params(model):
    total  = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    device = torch.device("cpu")
    model  = SSDC(num_classes=80).to(device).eval()

    # Input: batch=1, 3ch, 640x640
    dummy = torch.zeros(1, 3, 640, 640).to(device)

    # ── Parameter count ──────────────────────────────────────────────────────
    total_params, trainable_params = count_params(model)
    print(f"\n{'='*55}")
    print(f"  SSDC Architecture Analysis")
    print(f"{'='*55}")
    print(f"  Total parameters    : {total_params:,}  "
          f"({total_params/1e6:.2f} M)")
    print(f"  Trainable parameters: {trainable_params:,}  "
          f"({trainable_params/1e6:.2f} M)")

    # ── GFLOPs via thop ──────────────────────────────────────────────────────
    # thop needs a single tensor output; wrap to return only cls from P3
    class SSDCWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x):
            outs = self.m(x)
            # Return all tensors flattened so thop can trace
            return tuple(t for level in outs for t in level)

    wrapper = SSDCWrapper(model)
    macs, params = profile(wrapper, inputs=(dummy,), verbose=False)
    macs_fmt, params_fmt = clever_format([macs, params], "%.3f")
    gflops = macs * 2 / 1e9

    print(f"\n  MACs  (thop)         : {macs_fmt}")
    print(f"  GFLOPs (MACs×2/1e9) : {gflops:.1f}")
    print(f"  Params (thop)        : {params_fmt}")
    print(f"{'='*55}\n")

    # ── Per-module breakdown ─────────────────────────────────────────────────
    print("  Per-module parameter breakdown:")
    for name, module in model.named_children():
        p = sum(x.numel() for x in module.parameters())
        print(f"    {name:<15} {p:>12,}  ({p/1e6:.2f} M)")
    print()
