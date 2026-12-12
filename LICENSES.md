# Commercial License Compliance Manifest

The default `soccer_analytics` production pipeline (`--backend rtdetr_v2 --ocr-backend parseq`) uses **100% permissive commercial-safe licenses (Apache-2.0 / MIT / BSD)** with **zero AGPL-3.0 / GPL copyleft dependencies**, enabling closed-source SaaS / API deployment and full client IP ownership.

| Component | Package / Model | License | Commercial Closed-Source SaaS Safe? |
|---|---|---|---|
| **Player & Ball Detection** | `PekingU/rtdetr_v2_r50vd` (`transformers`) | **Apache-2.0** | Yes |
| **Multi-Object Tracker & Re-ID** | Standalone `Deep-EIoU` + Optical-Flow GMC + Appearance/Jersey Re-ID (`tracking/player_tracker.py`) | **Client-Owned / MIT** | Yes |
| **GPU Jersey Recognition** | `baudm/parseq` (`PARSeq`) | **Apache-2.0** | Yes |
| **Optional CPU OCR Fallback** | `rapidocr` / `onnxruntime` | **Apache-2.0 / MIT** | Yes |
| **Computer Vision & Optical Flow** | `opencv-contrib-python` | **Apache-2.0** | Yes |
| **Scientific & ML Utilities** | `numpy`, `scipy`, `scikit-learn`, `pillow`, `psutil` | **BSD-3-Clause / HPND** | Yes |
| **Deep Learning Runtime** | `torch`, `torchvision`, `timm`, `safetensors` | **BSD-3-Clause / Apache-2.0** | Yes |

## Compliance Notes for Production Training
1. **No Ultralytics AGPL-3.0 in default stack**: `ultralytics` has been removed from `requirements.txt` and `tracking/player_tracker.py` no longer imports `ultralytics.trackers`. Legacy `--backend yolo` is optional only for local comparison.
2. **Training Data Compliance**: Academic benchmarks such as SoccerNet are strictly non-commercial NDA. Commercial production fine-tuning (RT-DETRv2 / RF-DETR / PARSeq / T-DEED) must use client-authorized match footage and commercially licensed / CC-BY datasets.
