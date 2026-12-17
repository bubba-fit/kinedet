<p align="center">
  <img src="assets/kinedet-banner.png" alt="KineDet (KD) — Real-Time, On-Device Gym Equipment Detector" width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-10b981.svg" alt="License: Apache-2.0" /></a>
  <a href="https://huggingface.co/bubba-fit/kinedet"><img src="https://img.shields.io/badge/Hugging_Face-bubba--fit%2Fkinedet-ffd21e.svg" alt="Hugging Face" /></a>
  <a href="https://github.com/bubba-fit/kinedet/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/Release-v0.1.0-38bdf8.svg" alt="Release v0.1.0" /></a>
  <a href="https://github.com/bubba-fit/kinedet/actions/workflows/ci.yml"><img src="https://github.com/bubba-fit/kinedet/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

**KineDet (`KD`) finds gym equipment in video — barbells, plates, dumbbells, and benches — fast enough to run on-device with no video upload.**

`kd-gym-tiny-640` is an Apache-2.0 fine-tuned `YOLOX-Tiny` (640×640, **5.03M params**, **20.18 MB ONNX**) built by [Bubba Fit](https://github.com/bubba-fit) for private, zero-cloud lifting mechanics.

- **Weights & Model Card:** [huggingface.co/bubba-fit/kinedet](https://huggingface.co/bubba-fit/kinedet)
- **GitHub Release (`v0.1.0`):** [github.com/bubba-fit/kinedet/releases/tag/v0.1.0](https://github.com/bubba-fit/kinedet/releases/tag/v0.1.0)

---

## See It in Action

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/demo-barbell-cycles.gif" alt="Procedural Blender Cycles barbell press tracked by KineDet with bar-path drift overlay" width="100%" /><br />
      <sub><strong>Barbell endcap &amp; path drift (synthetic Cycles render).</strong> Generated with the same procedural generator used in training (in-distribution); centimeter scale is known from the 3D scene and the path overlay is from the Bubba tracking pipeline.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="assets/demo-real-dumbbell.gif" alt="Real-world 75 lb dumbbell row tracked by KineDet with rep tempo curve" width="100%" /><br />
      <sub><strong>Real-world 75 lb dumbbell row (150/150 frames detected).</strong> Single-user real footage from the same gym domain; <code>dumbbell</code> and <code>bench</code> are v0.1's two strongest classes. The rep-tempo overlay is produced by the Bubba app.</sub>
    </td>
  </tr>
</table>

---

## How It Compares

<p align="center">
  <img src="assets/benchmark-comparison.png" alt="Real-Gym Equipment Benchmark: 8-class Real-Gym v2 mAP@0.50 vs RTX 3080 FP32 latency and KineDet per-class AP@0.50" width="100%" />
</p>

> **Fairness note:** All baseline detectors below were evaluated **zero-shot** — none was trained on these 8 lifting classes (`YOLOv8s-OIV7` only has labels for 3 of 8 classes; `YOLO11s COCO` covers 1 of 8). This benchmark answers **"what can you ship today at this size and license?"**, not **"which architecture is better?"**. On the 3 classes OIV7 actually covers (`dumbbell`, `bench`, `pull_up_bar`), KineDet scores **45.38%** vs **30.22%** (**1.50×**).

| Model | License | Params | RTX 3080 FP32 (model / pipeline) | Real v2 mAP50 (79 frames) | Legacy Real mAP50 (18 frames) | Real Empty FP (of 24, ≥0.45 / ≥0.30) |
|---|---|---:|---:|---:|---:|---:|
| **`kd-gym-tiny-640` (fine-tuned)** | **Apache-2.0** | **5.03M** | **5.74 / 8.14 ms** | **27.85%** | **31.51%** | **0 / 0** |
| `YOLOv8s-OIV7` (zero-shot, 3/8 classes) | AGPL-3.0 | 11.37M | 6.13 / 7.51 ms | 11.33% | 4.93% | 0 / 0 |
| `OWLv2-base` (zero-shot teacher, 960 px) | Apache-2.0 | 154.97M | 108.03 / 151.92 ms | **29.48%** | **52.14%** | 0 / 18 |

- **Teacher vs. edge trade-off:** `OWLv2-base` (the 155M-parameter Apache-2.0 model used during offline auto-labeling) still leads on real photos (`29.48%` vs `27.85%` on Real v2; `52.14%` vs `31.51%` on Legacy Real, winning 6 of 8 classes). `kd-gym-tiny-640` is **30.8× smaller** and runs in the YOLO-s speed class (`5.74 ms` FP32 forward / `8.14 ms` full pipeline on RTX 3080; `4.6×` faster than OWLv2 in FP16 forward pass; **`7.59 ms` median** on Apple M4 desktop Core ML FP32 in [benchmarks/apple_m4_coreml.json](benchmarks/apple_m4_coreml.json)).
- **Empty-frame false positives:** `0/24` on the two real test splits (`0/91` including 67 in-distribution synthetic negatives). Note that 24 real empty frames is too small to bound the true false-positive rate below ~12%, and on our separate 50-frame Open Images negative validation split the checkpoint recorded `1/50` at `0.45` and `2/50` at `0.30`. No confidence intervals were computed.
- **Full 7-model report** (including `YOLOE-11S-seg`, `YOLO-World v2-S`, `YOLO11s COCO`, `OpenCLIP ViT-B/32`, `mAP50-95`, FP16 timings, and in-distribution Blender v2 scores): [BENCHMARK.md](BENCHMARK.md) and [benchmark_results.json](benchmark_results.json).

---

## Quickstart (Images & Video)

`scripts/infer_onnx.py` automatically downloads `kd-gym-tiny-640.onnx` from Hugging Face on first run (or pass `--model /path/to/kd-gym-tiny-640.onnx`):

```bash
git clone https://github.com/bubba-fit/kinedet.git && cd kinedet
pip install -r requirements.txt
python scripts/infer_onnx.py photo.jpg --conf 0.45 --save annotated.jpg
```

Works on video clips too (`.mp4`, `.mov`, `.avi`, `.mkv`):

```bash
python scripts/infer_onnx.py lift.mp4 --conf 0.45 --save tracked.mp4
```

To verify downloaded weight checksums manually:

```bash
python -c "from huggingface_hub import hf_hub_download; [hf_hub_download('bubba-fit/kinedet', f, local_dir='weights') for f in ('kd-gym-tiny-640.onnx', 'kd-gym-tiny-640.pth')]"
(cd weights && sha256sum -c SHA256SUMS)
```

---

## Unseen Real-World Outputs (CC BY 2.0)

Live `kd-gym-tiny-640.onnx` predictions (`conf >= 0.45`) on six **unseen** CC BY 2.0 Open Images V7 photos excluded from training — including an honest partial miss in a dark weight room and an outdoor park bench hard negative:

<p align="center">
  <img src="assets/demo-openimages-grid.png" alt="Six unseen CC BY 2.0 Open Images V7 real gym photos with live kd-gym-tiny-640 detections, an honest partial miss, and a hard negative" width="100%" />
</p>

<sub>Photos reproduced under <a href="https://creativecommons.org/licenses/by/2.0/">CC BY 2.0</a> with detection boxes and captions added. Full photographer credits &amp; source links in <a href="THIRD_PARTY_NOTICES.md">THIRD_PARTY_NOTICES.md</a>.</sub>

---

## 8 Lifting-Biomechanics Classes

Honest v0.1 performance on the 79-image locked real-gym holdout (`Real v2`, 371 annotated boxes):

| ID | Class | Kinematic Purpose | Real v2 AP50 | Status in v0.1 |
|---:|---|---|---:|---|
| 4 | `bench` | Flat, incline, and utility weight benches | **78.0%** | **Works today** |
| 2 | `dumbbell` | Hex, round, and adjustable dumbbells | **50.3%** | **Works today** |
| 1 | `barbell_shaft` | Barbell shaft & bar angle | **39.6%** | **Works today** |
| 7 | `plate` | Bumper and iron weight plates | **33.1%** | **Works today** |
| 0 | `barbell_endcap` | Olympic sleeve endcap for bar-path tracking | 14.0% | Early |
| 5 | `pull_up_bar` | Rack, wall, doorway, and outdoor bars | 7.9% | Early |
| 3 | `kettlebell` | Floor, racked, and held kettlebells | 0.0% | Not yet on real gyms (v0.2 focus) |
| 6 | `cable_handle` | D-handles and cable attachments | 0.0% | Not yet on real gyms (v0.2 focus) |

---

## What's Open, What Isn't

We want zero ambiguity about what is and isn't open in v0.1:

| Component | Status | Details |
|---|---|---|
| **Inference, evaluation, training & export scripts** | **Open (Apache-2.0)** | `scripts/infer_onnx.py`, `scripts/eval_coco.py`, `scripts/train.py`, `scripts/export_onnx.py`, `scripts/export_coreml.py`, `scripts/export_tflite.py`, `scripts/benchmark_coreml.py` |
| **Model weights (`.onnx`, `.pth`)** | **Open (Apache-2.0)** | Released on [Hugging Face](https://huggingface.co/bubba-fit/kinedet) & [GitHub Releases](https://github.com/bubba-fit/kinedet/releases/tag/v0.1.0) with verified `SHA256SUMS` |
| **Synthetic scene generator** | **Open (Apache-2.0)** | `scripts/generate_synthetic_blender.py` (procedural path-traced Blender 5.2 Cycles scenes) |
| **Open Images V7 manifest** | **Open (CC BY 2.0 metadata)** | `data/openimages_v7_ccby2_manifest.csv` — all 528 ImageIDs, 402 contributors, Flickr URLs & SHA-256s |
| **Benchmark results & parity proofs** | **Open (Apache-2.0)** | `BENCHMARK.md`, `benchmark_results.json`, `benchmarks/apple_m4_coreml.json` |
| **Private first-party gym photos** | **Not redistributed** | 850 consented training frames + 97 locked real-gym holdout frames (kept private for athlete privacy) |

Because the private real-gym subset is not redistributed, **v0.1 is an open-code, open-weights release** — not a full open-data [OSAID](https://opensource.org/ai/open-source-ai-definition) release. You can reproduce or fine-tune using `scripts/train.py`, the included Blender generator, and the public CC BY 2.0 Open Images manifest.

---

## Training Data & Limitations

- **Training mix (4,592 images):**
  - `3,214` procedural path-traced Blender 5.2 Cycles renders (`scripts/generate_synthetic_blender.py`)
  - `528` visually audited CC BY 2.0 Open Images V7 photos & hard negatives across `402` contributors (`data/openimages_v7_ccby2_manifest.csv`)
  - `850` consented private first-party gym frames from a single owner's multi-session media library (never redistributed)
- **Base architecture & provenance:** Megvii `YOLOX-Tiny` (pinned commit `6ddff4824372906469a7fae2dc3206c7aa4bbaee`), initialized from Megvii's COCO-pretrained `yolox_tiny.pth` (`0.1.1rc0`). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream licensing disclosures (not legal advice).
- **Known limitations (v0.1):**
  - `kettlebell` (`9` test boxes) and `cable_handle` (`13` test boxes) score `0%` AP50 on our held-out real test split despite scoring `100%` on in-distribution synthetic renders; `pull_up_bar` (`7.9%`) and `barbell_endcap` (`14.0%`) need broader multi-gym camera-angle and lighting diversity.
  - Private real-gym training and evaluation splits were separated by session/day from one owner's library (some gym environments recur across days). The test set is small (`79` Real v2 images + `18` Legacy Real images) with no confidence intervals.
  - GPU/CPU benchmarks measure an RTX 3080 / Ryzen 9 5950X Linux workstation; Core ML numbers (`7.59 ms` median FP32, max parity diff `6.50e-6` vs PyTorch) measure an **Apple M4 desktop chip** — physical phone NPU latency should be measured on target phones.

---

<details>
<summary><strong>Full 7-Model Benchmark Tables, Tensor Contract, Training &amp; Mobile Export Commands</strong></summary>

### 7-Model Overall Comparison (RTX 3080, Batch-1 FP32 Latency)

| Model | License | Params | File Size | GPU ms (model / pipe) | CPU ms (model) | Real v2 mAP50 | Legacy Real mAP50 | Blender v2 mAP50* | Empty FP (all 91, ≥0.45 / ≥0.30) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kd-gym-tiny-640` (ours)** | **Apache-2.0** | **5.03M** | **20.33 MB `.pth` / 20.18 MB `.onnx`** | **5.74 / 8.14** | **40.07** | **27.85%** | **31.51%** | **91.25%** | **0/91 / 0/91** |
| `YOLOv8s-OIV7` (601 classes, 3/8 overlap) | AGPL-3.0 | 11.37M | 22.99 MB | 6.13 / 7.51 | 53.72 | 11.33% | 4.93% | 4.11% | 0/91 / 0/91 |
| `YOLOE-11S-seg` (open-vocab) | AGPL-3.0 | 13.71M | 27.80 MB | 12.71 / 14.42 | 63.71 | 10.18% | 25.05% | 11.26% | 14/91 / 40/91 |
| `YOLO-World v2-S` (open-vocab) | AGPL-3.0 | 12.76M | 25.92 MB | 6.59 / 7.91 | 57.73 | 6.88% | 19.70% | 10.76% | 12/91 / 22/91 |
| `YOLO11s` (COCO-80, 1/8 overlap) | AGPL-3.0 | 9.46M | 19.31 MB | 6.63 / 7.93 | 44.67 | 4.16% | 1.68% | 6.16% | 0/91 / 0/91 |
| `OWLv2-base` (960 px teacher) | Apache-2.0 | 154.97M | 619.92 MB | 108.03 / 151.92 | 1682.85 | 29.48% | 52.14% | 38.99% | 0/91 / 22/91 |
| `OpenCLIP ViT-B/32` (presence only) | MIT | 151.28M | 353.98 MB | 3.32 / 5.24 | 25.71 | N/A† | N/A† | N/A† | — |

*\*Blender v2 is in-distribution synthetic data rendered with the same procedural generator as KineDet's training data. `Empty FP (all 91)` sums 19 Real v2 + 5 Legacy Real + 67 Blender v2 negatives; competitor FPs occur predominantly on synthetic negatives.*  
*†OpenCLIP outputs image-level presence scores (`0.558` AUROC on Real v2) and does not localize bounding boxes.*

### Real-Gym v2 Per-Class AP50 (%)

| Model | Endcap | Shaft | Dumbbell | Kettlebell | Bench | Pull-up | Handle | Plate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kd-gym-tiny-640` (5.0M)** | 13.96 | 39.57 | **50.27** | 0.00 | **78.00** | 7.87 | 0.00 | 33.10 |
| `YOLOv8s-OIV7` (11.4M) | 0.00 | 0.00 | 32.25 | 0.00 | 58.42 | 0.00 | 0.00 | 0.00 |
| `YOLOE-11S-seg` (13.7M) | 2.03 | 3.43 | 0.00 | 1.19 | 31.48 | 3.98 | 0.53 | 38.82 |
| `YOLO-World v2-S` (12.8M) | 0.00 | 0.00 | 0.23 | 1.26 | 49.93 | 0.14 | 0.00 | 3.47 |
| `OWLv2-base` (155M teacher) | **16.69** | **66.41** | 18.43 | **20.35** | 40.17 | **14.72** | **8.99** | **50.07** |

### Tensor Contract & Parity
- **Input (`image`):** `float32`, `(1, 3, 640, 640)`, RGB `[0..255]`, top-left aspect-preserving resize (`int(h * scale)`, `int(w * scale)`) padded on right/bottom with `(114, 114, 114)`. RGB→BGR channel swap is baked into the graph.
- **Output (`predictions`):** `float32`, `(1, 8400, 13)` in YOLOX stride order `8, 16, 32` (`dx, dy, log_w, log_h` + sigmoid `objectness` + 8 sigmoid class probabilities).
- **Verified Numerical Parity vs. PyTorch FP32** ([benchmarks/apple_m4_coreml.json](benchmarks/apple_m4_coreml.json)):
  - ONNX opset 17 (`kd-gym-tiny-640.onnx`): max abs error `8.45e-6`, mean abs error `3.00e-7`.
  - Core ML FP32 (`KDGymTiny640.mlpackage`, `20.24 MB`): max abs error `6.50e-6`, mean abs error `2.34e-7`, Apple M4 `.all` median latency `7.59 ms` (p95 `7.72 ms`).

### Evaluate on Your Own COCO Dataset
```bash
pip install pycocotools
python scripts/eval_coco.py --annotations val.json --images images/ --out metrics.json
```

### Fine-Tune or Retrain (`YOLOX-Tiny 640`)
```bash
git clone https://github.com/Megvii-BaseDetection/YOLOX.git
git -C YOLOX checkout 6ddff4824372906469a7fae2dc3206c7aa4bbaee
python scripts/train.py --yolox-repo YOLOX --train-json train.json --train-images images/ --weights weights/kd-gym-tiny-640.pth
```

### Export to ONNX, iOS Core ML & Android LiteRT
```bash
# PyTorch (.pth) -> ONNX opset 17
python scripts/export_onnx.py YOLOX weights/kd-gym-tiny-640.pth --output kd-gym-tiny-640.onnx

# PyTorch (.pth) -> Core ML FP32 (.mlpackage)
pip install torch coremltools
python scripts/export_coreml.py YOLOX weights/kd-gym-tiny-640.pth --output KDGymTiny640.mlpackage

# ONNX -> Android LiteRT / TFLite (.tflite)
pip install onnx2tf tensorflow tf_keras onnx-graphsurgeon sng4onnx
python scripts/export_tflite.py weights/kd-gym-tiny-640.onnx --out exports/tflite
```

</details>

---

## Roadmap (`v0.2` and Beyond)

- **v0.2 (Strength):** Public hand-labeled CC BY evaluation split, expanded multi-gym real training coverage for `kettlebell`, `cable_handle`, `pull_up_bar`, and `barbell_endcap`, physical iPhone/Android NPU benchmarks, and re-evaluating `YOLOX-S` once real-gym diversity grows.
- **Future:** Expanding KineDet beyond strength training to multi-sport kinematic tracking (basketball, golf, baseball, football).

---

## License, Attribution & Citation

Released under the **Apache License 2.0** — see [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Contributions welcome via [CONTRIBUTING.md](CONTRIBUTING.md).

```bibtex
@software{bubba_fit_kinedet_2026,
  author  = {{Bubba Fit}},
  title   = {KineDet (KD): Open On-Device Gym Equipment Detector},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/bubba-fit/kinedet},
  license = {Apache-2.0}
}
```
