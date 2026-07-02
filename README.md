# SSDC — Structure-Specific Dynamic Convolution

Official PyTorch architecture implementation for:

**"Enhancing Object Detection with SSDC: Integrating Dynamic Convolution and Attention Mechanisms for Improved Performance"**

*The European Journal on Artificial Intelligence, 2025*

---

## Architecture

SSDC integrates three components into a unified single-stage detection pipeline:

| Module | Role |
|--------|------|
| **CSPDarknet-53** | Backbone — extracts C3/C4/C5 features at strides 8/16/32 |
| **DLPAN** | Neck — Dynamic Local Path Aggregation with multi-dilation branches |
| **DCQH** | Head — Dynamic Cross-Query Head with decoupled cls/reg branches |

## Model Statistics (640×640 input, COCO 80 classes)

Computed analytically using `thop`:

| Component | Params (M) | GFLOPs |
|-----------|-----------|--------|
| Backbone  | 26.24     | —      |
| Neck      | 7.00      | —      |
| Head (×3) | 22.95     | —      |
| **Total** | **56.21** | **235.0** |

## Files

```
ssdc_model.py       — Full SSDC model + thop measurement script
backbone.py         — CSPDarknet-53
dlpan.py            — DLPAN neck
dcqh.py             — DCQH detection head
measure_baselines.py — Baseline comparison measurements
```

## Requirements

```
torch >= 1.10
thop
```

## Usage

```python
from ssdc_model import SSDC
import torch

model = SSDC(num_classes=80).eval()
x = torch.zeros(1, 3, 640, 640)
outputs = model(x)  # returns (out_p3, out_p4, out_p5)
```

## Measure GFLOPs and Parameters

```bash
python ssdc_model.py
```

## Citation

```bibtex
@article{ibrahim2025ssdc,
  title   = {Enhancing Object Detection with {SSDC}: Integrating Dynamic 
             Convolution and Attention Mechanisms for Improved Performance},
  author  = {Ibrahim, Abdulhamid Victor and others},
  journal = {The European Journal on Artificial Intelligence},
  year    = {2025}
}
```
