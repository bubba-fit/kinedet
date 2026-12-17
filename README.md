# KineDet (`KD`) — Open Athletic & Gym Equipment Detector

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-22c55e.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-bubba--fit%2Fkinedet-ffd21e.svg)](https://huggingface.co/bubba-fit/kinedet)
[![Release v0.1.0](https://img.shields.io/badge/Release-v0.1.0-38bdf8.svg)](https://github.com/bubba-fit/kinedet/releases/tag/v0.1.0)

**Apache-2.0 real-time, on-device athletic equipment & kinematic anchor detector (`kd-gym-tiny-640` · YOLOX-Tiny 640 · 5.03M params · 20.2 MB ONNX).**

- **Weights & Model Card (Hugging Face):** https://huggingface.co/bubba-fit/kinedet
- **GitHub Release (`v0.1.0`):** https://github.com/bubba-fit/kinedet/releases/tag/v0.1.0

Built by [Bubba Fit](https://github.com/bubba-fit) for private, zero-cloud movement intelligence on mobile devices (iOS Core ML + Android LiteRT/TFLite + ONNX Runtime) — starting with strength equipment today and expanding to multi-sport coaching (basketball, golf, baseball, football) tomorrow.

- **2.46× higher real-gym mAP50** than the strongest competing real-time 640 px edge detector (`YOLOv8s-OIV7`), **2.74×** `YOLOE-11S`, and **4.05×** `YOLO-World v2-S`.
- **Within 1.63 pp of Google's 155M-parameter `OWLv2` teacher** (`27.85%` vs `29.48%` on real gym holdout) while being **30.8× smaller** (`5.03M` vs `154.97M`), **18.8× faster on GPU** (`5.74 ms` vs `108.03 ms`), and **42× faster on CPU** (`40.1 ms` vs `1,682.9 ms`).
- **0 / 91 empty-frame false positives** across all real and synthetic negative scenes (at both `0.45` and `0.30` confidence).
- **8.67 ms (115 FPS)** median latency on Apple M4 (`Core ML FP32`, max parity error `1.79e-5` vs PyTorch).
- **100% Apache-2.0** — commercial-safe for iOS, Android, and embedded apps (no AGPL-3.0 copyleft restrictions).

---

## 8 Lifting-Biomechanics Classes

Off-the-shelf COCO and OpenImages detectors omit lifting-specific geometry (such as `barbell_endcap` for side-profile bar-path drift tracking). `kd-gym-tiny-640` targets 8 classes:

| ID | Class | Purpose |
|---:|---|---|
| 0 | `barbell_endcap` | Olympic sleeve endcap for bar-path tracking |
| 1 | `barbell_shaft` | Barbell shaft & bar angle |
| 2 | `dumbbell` | Hex, round, and adjustable dumbbells |
| 3 | `kettlebell` | Floor, racked, and held kettlebells |
| 4 | `bench` | Flat, incline, and utility weight benches |
| 5 | `pull_up_bar` | Rack, wall, doorway, and outdoor bars |
| 6 | `cable_handle` | D-handles and cable attachments |
| 7 | `plate` | Bumper and iron weight plates |

---

## Real-Time On-Device Edge Benchmark

Evaluated locally on an NVIDIA RTX 3080 across **494 locked test images** (79 wide full-frame real gym scenes / 371 boxes / 19 negatives; 18 legacy real gym scenes / 31 boxes / 5 negatives; 397 photoreal Blender 5.2 Cycles scenes / 1,490 boxes / 67 negatives). Full methodology, prompts, FP16 timings, and per-class tables are in [BENCHMARK.md](BENCHMARK.md) and [benchmark_results.json](benchmark_results.json).

### Overall Accuracy, Latency & Footprint (Batch-1 FP32)

| Model | License | Params | Size | GPU ms | CPU ms | Real v2 mAP50 | Legacy Real mAP50 | Blender v2 mAP50 | Empty FP (≥0.45 / ≥0.30) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kd-gym-tiny-640` (`YOLOX-Tiny 640`)** | **Apache-2.0** | **5.03M** | **20.3 MB** | **5.74** | **40.07** | **27.85%** | **31.51%** | **91.25%** | **0/91 / 0/91** |
| `YOLOv8s-OIV7` (601 classes) | AGPL-3.0 | 11.37M | 23.0 MB | 6.13 | 53.72 | 11.33% | 4.93% | 4.11% | 0/91 / 0/91 |
| `YOLOE-11S-seg` (open-vocab) | AGPL-3.0 | 13.71M | 27.8 MB | 12.71 | 63.71 | 10.18% | 25.05% | 11.26% | 14/91 / 40/91 |
| `YOLO-World v2-S` (open-vocab) | AGPL-3.0 | 12.76M | 25.9 MB | 6.59 | 57.73 | 6.88% | 19.70% | 10.76% | 12/91 / 22/91 |
| `YOLO11s` (COCO-80) | AGPL-3.0 | 9.46M | 19.3 MB | 6.63 | 44.67 | 4.16% | 1.68% | 6.16% | 0/91 / 0/91 |
| `OWLv2-base` (960 px teacher) | Apache-2.0 | 154.97M | 619.9 MB | 108.03 | 1682.85 | 29.48% | 52.14% | 38.99% | 0/91 / 22/91 |
| `OpenCLIP ViT-B/32` (presence only) | MIT | 151.28M | 354.0 MB | 3.32 | 25.71 | 0.00%* | 0.00%* | 0.00%* | — |

*\*OpenCLIP outputs image-level presence scores (0.558 AUROC on Real v2) and cannot localize bounding boxes.*

### Real-Gym v2 Per-Class AP50 (%)

| Model | Endcap | Shaft | Dumbbell | Kettlebell | Bench | Pull-up | Handle | Plate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kd-gym-tiny-640` (5.0M)** | 13.96 | 39.57 | **50.27** | 0.00 | **78.00** | 7.87 | 0.00 | 33.10 |
| `YOLOv8s-OIV7` (11.4M) | 0.00 | 0.00 | 32.25 | 0.00 | 58.42 | 0.00 | 0.00 | 0.00 |
| `YOLOE-11S` (13.7M) | 2.03 | 3.43 | 0.00 | 1.19 | 31.48 | 3.98 | 0.53 | 38.82 |
| `YOLO-World v2-S` (12.8M) | 0.00 | 0.00 | 0.23 | 1.26 | 49.93 | 0.14 | 0.00 | 3.47 |
| `OWLv2-base` (155M teacher) | **16.69** | **66.41** | 18.43 | **20.35** | 40.17 | **14.72** | **8.99** | **50.07** |

---

## Quickstart (ONNX Runtime)

Download `kd-gym-tiny-640.onnx` from [Hugging Face (`bubba-fit/kinedet`)](https://huggingface.co/bubba-fit/kinedet) or the [GitHub `v0.1.0` release](https://github.com/bubba-fit/kinedet/releases/tag/v0.1.0) and verify its SHA-256 against [weights/SHA256SUMS](weights/SHA256SUMS):

```bash
pip install huggingface_hub onnxruntime opencv-python-headless numpy
hf download bubba-fit/kinedet kd-gym-tiny-640.onnx --local-dir .
python scripts/infer_onnx.py kd-gym-tiny-640.onnx photo.jpg --conf 0.45 --save annotated.jpg
```

### Tensor Contract
- **Input (`image`):** `float32`, shape `(1, 3, 640, 640)`, RGB `[0..255]`, aspect-preserving top-left resize with `(114, 114, 114)` padding on right/bottom. (RGB→BGR permutation is baked into the graph.)
- **Output (`predictions`):** `float32`, shape `(1, 8400, 13)`, YOLOX stride order `8, 16, 32` (`dx, dy, log_w, log_h` + sigmoid `objectness` + 8 sigmoid class probabilities).

### Mobile Exports
- **iOS / macOS (Core ML FP32, `8.67 ms` on Apple M4):**
  ```bash
  python scripts/export_coreml.py /path/to/YOLOX kd-gym-tiny-640.pth --output KDGymTiny640.mlpackage
  ```
- **Android (LiteRT / TFLite):**
  ```bash
  python scripts/export_tflite.py kd-gym-tiny-640.onnx --out exports/tflite
  ```

---

## Training Methodology & Known Limitations

- **Base architecture:** Megvii `YOLOX-Tiny` (Apache-2.0, pinned rev `6ddff4824372906469a7fae2dc3206c7aa4bbaee`), fine-tuned at `640×640` with differential backbone LR, ModelEMA, Mosaic/MixUp + equipment-biased zoom-in crops, and a 15-epoch no-mosaic L1 refinement tail.
- **Training mix (4,592 images, 14,794 boxes):**
  - 3,214 procedural photoreal Blender 5.2 Cycles scenes (`scripts/generate_synthetic_blender.py`)
  - 528 visually audited CC BY 2.0 Open Images V7 real-gym photos & hard negatives across 402 photographers (auto-labeled via Apache-2.0 OWLv2 + geometric filtering)
  - 850 consented private first-party real-gym frames (never redistributed)
- **Known limitations (v0.1):**
  - `kettlebell` and `cable_handle` have very few diverse real-world backgrounds in v0.1 (`0%` full-frame AP50 on our held-out real test split despite `100%` on synthetic and `real_val`); `pull_up_bar` is also early (`7.9%`). Expanding multi-gym real training coverage for these three classes is the #1 focus for v0.2.
  - Raw desktop GPU/CPU timings are reported above; actual phone NPU latency should be measured on target hardware (Apple M4 `.all` median is `8.67 ms` FP32).

---

## License

Code and weights are released under the **Apache License 2.0**. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
