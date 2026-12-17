# Real-time edge vision benchmark for gym equipment

**RTX 3080 Linux workstation · 16 December 2026 · 494 unique frames · 1,892 boxes · 91 empty frames**

**OWLv2 led on real images.** On real v2 its 29.48% mAP50 was 1.63 percentage points above KineDet’s 27.85%. Both kept all 19 empty frames clear at 0.45. At 0.30, OWLv2 flagged 16 and KineDet flagged none. The confidence scales differ across detectors. The observed gap in mAP50 is descriptive. No significance test was run.

**KineDet `kd-gym-tiny-640` (internal ID `bubba-gym-det`) led the 640-pixel models on all three splits.** The closest on real v2 was YOLOv8s-OIV7 at 11.33%. KineDet’s RTX 3080 forward pass took 5.74 ms per frame versus 108.03 ms for OWLv2 at its native 960 pixels. KineDet scored 0% AP50 on real-v2 kettlebells and cable handles despite scoring 100% on both classes in Blender.

## Model comparison

Accuracy columns show mAP50 in percent. Latencies are batch-one FP32 median milliseconds per frame for the model forward pass. The final column counts empty real-v2 frames with a false detection at 0.45 and 0.30, respectively.

| Model | License | Input (px) | Params (M) | File (MB) | GPU (ms) | CPU (ms) | Real v2 | Legacy real | Blender v2 | FP (of 19) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KineDet `kd-gym-tiny-640` | Apache-2.0 | 640 | 5.03 | 20.33 | 5.74 | 40.07 | 27.85 | 31.51 | 91.25 | 0 / 0 |
| YOLO-World v2-S¹ | AGPL-3.0 | 640 | 12.76 | 25.92 | 6.59 | 57.73 | 6.88 | 19.70 | 10.76 | 1 / 1 |
| YOLOE-11S-seg¹ | AGPL-3.0 | 640 | 13.71 | 27.80 | 12.71 | 63.71 | 10.18 | 25.05 | 11.26 | 0 / 0 |
| YOLOv8s-OIV7 | AGPL-3.0 | 640 | 11.37 | 22.99 | 6.13 | 53.72 | 11.33 | 4.93 | 4.11 | 0 / 0 |
| YOLO11s COCO | AGPL-3.0 | 640 | 9.46 | 19.31 | 6.63 | 44.67 | 4.16 | 1.68 | 6.16 | 0 / 0 |
| OWLv2 Base ensemble | Apache-2.0 | 960 | 154.97 | 619.92 | 108.03 | 1682.85 | 29.48 | 52.14 | 38.99 | 0 / 16 |
| OpenCLIP ViT-B/32² | MIT | 224 | 151.28 | 353.98 | 3.32 | 25.71 | 0.00 | 0.00 | 0.00 | — |

¹ Each split uses the better of two prompt sets by mAP50. These optimistic, test-selected results combine different runs. The fixed runs appear below.

² OpenCLIP only predicts presence. All localization scores are zero by convention. Its false positives are reported separately.

## Locked splits

All three splits matched the annotation and ordered image-content hashes in the original export. The same full frames were used for every model. No crops, test-time augmentation, or Blender subsampling were used.

| Split | Annotation set | Frames | Boxes | Positive | Empty |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Real v2 | `real_test_v2_clean.json` | 79 | 371 | 60 | 19 |
| Legacy real | `real_test.json` | 18 | 31 | 13 | 5 |
| Blender v2 | `instances_test.json` | 397 | 1490 | 330 | 67 |

**Reproduction check.** The rerun of `kd-gym-tiny-640.pth` matched the exported metrics and the SHA-256 of each serialized full-frame detection list exactly. The locked run and its saved predictions were left untouched.

Checkpoint SHA-256  
`201c0ba074dbcd27ce997f768cea86095d0c24a4cd5e9d58ad369f7ea65deb3b`

## Localization and false positives

Each pair is **mAP50 / mAP50–95** in percent. COCOeval averages across all eight classes. Each class occurs in every split, so a missing detector label contributes zero.

| Model | Real v2 | Legacy real | Blender v2 |
| :--- | ---: | ---: | ---: |
| KineDet `kd-gym-tiny-640` | 27.85 / 13.55 | 31.51 / 21.13 | 91.25 / 72.64 |
| YOLO-World v2-S¹ | 6.88 / 2.80 | 19.70 / 14.71 | 10.76 / 7.56 |
| YOLOE-11S-seg¹ | 10.18 / 6.08 | 25.05 / 20.68 | 11.26 / 8.21 |
| YOLOv8s-OIV7 | 11.33 / 6.51 | 4.93 / 4.43 | 4.11 / 3.25 |
| YOLO11s COCO | 4.16 / 2.25 | 1.68 / 1.63 | 6.16 / 4.07 |
| OWLv2 Base ensemble | 29.48 / 17.06 | 52.14 / 37.62 | 38.99 / 29.28 |
| OpenCLIP ViT-B/32² | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |

### Empty frames

Each entry counts frames with at least one target box at **0.45 / 0.30** confidence, followed by rates in the same order. A frame is counted once even if it has several detections. The JSON also includes the number of false boxes.

| Model | Real v2 (19) | Legacy real (5) | Blender v2 (67) |
| :--- | ---: | ---: | ---: |
| KineDet `kd-gym-tiny-640` | 0 / 0 (0.0% / 0.0%) | 0 / 0 (0.0% / 0.0%) | 0 / 0 (0.0% / 0.0%) |
| YOLO-World v2-S¹ | 1 / 1 (5.3% / 5.3%) | 0 / 0 (0.0% / 0.0%) | 11 / 21 (16.4% / 31.3%) |
| YOLOE-11S-seg¹ | 0 / 0 (0.0% / 0.0%) | 0 / 1 (0.0% / 20.0%) | 14 / 39 (20.9% / 58.2%) |
| YOLOv8s-OIV7 | 0 / 0 (0.0% / 0.0%) | 0 / 0 (0.0% / 0.0%) | 0 / 0 (0.0% / 0.0%) |
| YOLO11s COCO | 0 / 0 (0.0% / 0.0%) | 0 / 0 (0.0% / 0.0%) | 0 / 0 (0.0% / 0.0%) |
| OWLv2 Base ensemble | 0 / 16 (0.0% / 84.2%) | 0 / 2 (0.0% / 40.0%) | 0 / 4 (0.0% / 6.0%) |

A zero count describes this sample. In particular, legacy real has only five negatives and one ground-truth instance each for kettlebells and cable handles.

## Per-class AP50

Percent, in class ID order from 0 to 7. End cap and shaft refer to the barbell. Handle means a cable attachment and plate means a weight plate. The first row gives the number of annotated boxes.

### Real v2

| Model | End cap | Shaft | Dumbbell | Kettlebell | Bench | Pull-up bar | Handle | Plate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Boxes** | 37 | 33 | 35 | 9 | 22 | 27 | 13 | 195 |
| KineDet `kd-gym-tiny-640` | 13.96 | 39.57 | 50.27 | 0.00 | 78.00 | 7.87 | 0.00 | 33.10 |
| YOLO-World v2-S¹ | 0.00 | 0.00 | 0.23 | 1.26 | 49.93 | 0.14 | 0.00 | 3.47 |
| YOLOE-11S-seg¹ | 2.03 | 3.43 | 0.00 | 1.19 | 31.48 | 3.98 | 0.53 | 38.82 |
| YOLOv8s-OIV7 | 0.00 | 0.00 | 32.25 | 0.00 | 58.42 | 0.00 | 0.00 | 0.00 |
| YOLO11s COCO | 0.00 | 0.00 | 0.00 | 0.00 | 33.28 | 0.00 | 0.00 | 0.00 |
| OWLv2 Base ensemble | 16.69 | 66.41 | 18.43 | 20.35 | 40.17 | 14.72 | 8.99 | 50.07 |
| OpenCLIP ViT-B/32² | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Legacy real

| Model | End cap | Shaft | Dumbbell | Kettlebell | Bench | Pull-up bar | Handle | Plate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Boxes** | 3 | 5 | 7 | 1 | 3 | 3 | 1 | 8 |
| KineDet `kd-gym-tiny-640` | 27.72 | 0.00 | 25.25 | 33.33 | 91.58 | 0.00 | 0.00 | 74.21 |
| YOLO-World v2-S¹ | 3.37 | 0.00 | 52.44 | 16.67 | 76.44 | 2.29 | 0.00 | 6.44 |
| YOLOE-11S-seg¹ | 5.93 | 10.40 | 0.00 | 50.00 | 66.34 | 1.29 | 20.00 | 46.44 |
| YOLOv8s-OIV7 | 0.00 | 0.00 | 5.74 | 0.00 | 33.66 | 0.00 | 0.00 | 0.00 |
| YOLO11s COCO | 0.00 | 0.00 | 0.00 | 0.00 | 13.47 | 0.00 | 0.00 | 0.00 |
| OWLv2 Base ensemble | 37.50 | 44.60 | 20.88 | 100.00 | 71.39 | 68.07 | 3.23 | 71.43 |
| OpenCLIP ViT-B/32² | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Blender v2

| Model | End cap | Shaft | Dumbbell | Kettlebell | Bench | Pull-up bar | Handle | Plate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Boxes** | 145 | 132 | 132 | 33 | 65 | 33 | 33 | 917 |
| KineDet `kd-gym-tiny-640` | 63.46 | 96.75 | 99.01 | 100.00 | 97.83 | 92.51 | 100.00 | 80.47 |
| YOLO-World v2-S¹ | 0.02 | 0.00 | 1.17 | 27.72 | 54.02 | 0.43 | 0.05 | 2.70 |
| YOLOE-11S-seg¹ | 0.07 | 0.00 | 1.53 | 22.15 | 45.96 | 0.27 | 0.20 | 19.88 |
| YOLOv8s-OIV7 | 0.00 | 0.00 | 0.05 | 0.00 | 32.85 | 0.00 | 0.00 | 0.00 |
| YOLO11s COCO | 0.00 | 0.00 | 0.00 | 0.00 | 49.28 | 0.00 | 0.00 | 0.00 |
| OWLv2 Base ensemble | 5.30 | 18.55 | 50.22 | 99.88 | 88.49 | 25.13 | 0.19 | 24.18 |
| OpenCLIP ViT-B/32² | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Presence classification

OpenCLIP ViT-B/32 uses the OpenAI weights with QuickGELU. A frame is positive if it contains any annotated box. The model compares “photo of gym weightlifting equipment” with “empty room or person without gym weights”. A two-way softmax probability of at least 0.50 predicts equipment. AUROC uses continuous scores and F1 uses equipment as the positive class.

| Split | Pos / neg | AUROC | Accuracy | F1 | TP | FP | TN | FN | Empty flagged at 0.45 / 0.30 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Real v2 | 60 / 19 | 0.5579 | 53.16% | 0.5843 | 26 | 3 | 16 | 34 | 4 / 9 |
| Legacy real | 13 / 5 | 0.9231 | 77.78% | 0.8182 | 9 | 0 | 5 | 4 | 0 / 0 |
| Blender v2 | 330 / 67 | 0.3027 | 44.58% | 0.5971 | 163 | 53 | 14 | 167 | 54 / 62 |

On real v2, always predicting equipment would give 75.95% accuracy (60/79). The two-prompt classifier got 42 of 79 frames right.

## Prompt and label checks

### Fixed prompts

For both open-vocabulary YOLO models, the descriptive set won on real v2 and Blender v2. The simple set won on legacy real. All secondary scores and false-positive counts for a given split use that same winning run. The pairs below show **mAP50 / mAP50–95** in percent for each fixed set.

| Model | Prompt set | Real v2 | Legacy real | Blender v2 |
| :--- | :--- | ---: | ---: | ---: |
| YOLO-World v2-S | simple | 5.45 / 2.43 | 19.70 / 14.71 | 8.92 / 6.16 |
| YOLO-World v2-S | descriptive | 6.88 / 2.80 | 17.42 / 13.43 | 10.76 / 7.56 |
| YOLOE-11S-seg | simple | 9.56 / 5.66 | 25.05 / 20.68 | 10.77 / 7.73 |
| YOLOE-11S-seg | descriptive | 10.18 / 6.08 | 23.37 / 20.93 | 11.26 / 8.21 |

| ID | Target | Simple | Descriptive | OWLv2 calibrated |
| :--- | :--- | :--- | :--- | :--- |
| 0 | `barbell_endcap` | barbell end cap | round barbell end cap | round barbell end cap |
| 1 | `barbell_shaft` | barbell shaft | metal barbell shaft bar | long metal weightlifting bar |
| 2 | `dumbbell` | dumbbell | dumbbell | hex dumbbell |
| 3 | `kettlebell` | kettlebell | kettlebell | a kettlebell with a handle |
| 4 | `bench` | weight bench | weightlifting gym bench | a gym workout bench |
| 5 | `pull_up_bar` | pull-up bar | pull up bar | horizontal overhead pullup bar |
| 6 | `cable_handle` | cable handle | gym cable handle | a gym cable handle |
| 7 | `plate` | weight plate | weight bumper plate | a bumper plate |

OWLv2 used the training-selected text entries from `calibration.json` and checkpoint revision `cfd3195ba4ea9592eec887ded089f4c08eff231d`. Only the prompts were carried over. All detectors used the same confidence cutoffs.

### Fixed vocabularies

The [Open Images V7 vocabulary](https://docs.ultralytics.com/datasets/detect/open-images-v7/) and the checkpoint contain 601 labels. **Dumbbell** (175) maps to dumbbell, **Bench** (41) and **Training bench** (551) map to bench, and **Horizontal bar** (254) maps to pull-up bar. The checkpoint has no **Barbell** label, so a whole-barbell proxy for the shaft is unavailable. **Plate** (395) is not a weight-plate label. End cap, shaft, kettlebell, cable handle and weight plate are uncovered. COCO maps only **bench** (13).

The primary evaluation takes the maximum score among relevant labels per anchor, combining bench aliases before NMS. This lets a relevant label survive even when an unrelated label has a higher score. The second row for each model requires the highest-scoring native label to be relevant. Entries are mAP50 in percent.

| Detector | Label selection | Real v2 | Legacy real | Blender v2 |
| :--- | :--- | ---: | ---: | ---: |
| YOLOv8s-OIV7 | Target labels first | 11.33 | 4.93 | 4.11 |
| YOLOv8s-OIV7 | Native top label first | 3.96 | 0.00 | 2.44 |
| YOLO11s COCO | Target labels first | 4.16 | 1.68 | 6.16 |
| YOLO11s COCO | Native top label first | 4.11 | 0.18 | 6.09 |

## Batch-one latency

Median milliseconds per frame. **Model** starts with a tensor already on the device and ends at decoded predictions. **Pipeline** starts with a decoded BGR frame and includes preprocessing, transfers, inference, class mapping, CPU NMS and box rescaling, or a presence probability. File reading, image decoding, display, model loading and one-time text encoding are excluded.

| Model | GPU FP32 model | GPU FP32 pipeline | CPU FP32 model | CPU FP32 pipeline | GPU FP16 model | GPU FP16 pipeline |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| KineDet `kd-gym-tiny-640` | 5.74 | 8.14 | 40.07 | 40.81 | 5.75 | 6.73 |
| YOLO-World v2-S | 6.59 | 7.91 | 57.73 | 58.71 | 6.61 | 7.70 |
| YOLOE-11S-seg | 12.71 | 14.42 | 63.71 | 65.57 | 8.13 | 9.55 |
| YOLOv8s-OIV7 | 6.13 | 7.51 | 53.72 | 54.86 | 4.87 | 5.97 |
| YOLO11s COCO | 6.63 | 7.93 | 44.67 | 45.71 | 6.80 | 7.94 |
| OWLv2 Base ensemble | 108.03 | 151.92 | 1682.85 | 1731.44 | 26.38 | 75.93 |
| OpenCLIP ViT-B/32 | 3.32 | 5.24 | 25.71 | 27.73 | 3.56 | 5.48 |

Measured on **NVIDIA GeForce RTX 3080** (10 GiB, driver 595.112.07) and **AMD Ryzen 9 5950X 16-Core Processor**. Each run used the same first 20 predecoded Blender frames for warmup and the next 100 for timing. OWLv2 CPU used the last two warmup frames and first five timed frames. Measurements were serial with synchronized GPU wall time, eight CPU threads pinned to eight physical cores and one inter-op thread. Timings describe this desktop. Phone runtimes require device measurements.

The runtime was PyTorch 2.15.0 eager with torchvision 0.29.2, CUDA 13.2, deterministic cuDNN, channels-last tensors, no TF32, and cached text embeddings. FP16 is a separate GPU timing run. All accuracy numbers use FP32. The JSON includes median, mean, p90, p95 and range.

## Evaluation details

- **Inputs.** KineDet uses BGR at 640 with right and bottom padding. Ultralytics uses centered RGB letterboxing at 640. OWLv2 uses the supplied 960-pixel RGB preprocessing. OpenCLIP preserves the full frame with a 224-pixel long side and centered padding in the CLIP mean color.
- **Scoring.** KineDet multiplies objectness by the best class probability. Other detectors use their decoded class scores. Each candidate gets one target label. After padding offsets are removed, the exported code requires a center inside the frame and keeps widths and heights between 0.003 and 1.5 times the corresponding frame dimension. Boxes are clipped before class-aware NMS.
- **Common limits.** Confidence ≥ 0.001, NMS IoU 0.45 and at most 24 boxes total per frame. COCOeval uses bounding boxes over all areas, 101 recall points and the standard 100-detection evaluation slot after the 24-box cap. mAP50 uses IoU 0.50. mAP50–95 averages ten IoUs from 0.50 through 0.95.
- **Accuracy batches.** KineDet, YOLO-World, YOLOE, YOLO11s and OpenCLIP used batches of 16. OIV7 used four and OWLv2 used two. All latency measurements used one frame.
- **Storage.** MB means 1,000,000 bytes in the original checkpoint. Parameter counts include the full unfused model. OWLv2 and OpenCLIP include their text towers. YOLO-World and YOLOE cache prompt embeddings from separate encoders of 353.98 MB and 599.76 MB, respectively. Their detector file sizes exclude these one-time encoders. YOLOE runs the published segmentation checkpoint and evaluation uses only its boxes.
- **Privacy.** All inference ran on an offline RTX 3080 Linux workstation with external networking disabled and read-only datasets. Only aggregate results and reproducibility metadata are included. No image-level records are published.

**Sources.** The KineDet export identifies Apache-2.0 and uses [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX). [Ultralytics 8.4.244](https://www.ultralytics.com/license) loaded the [v8.4.0 assets](https://github.com/ultralytics/assets/releases/tag/v8.4.0), including [YOLO-World](https://docs.ultralytics.com/models/yolo-world/) and [YOLOE](https://docs.ultralytics.com/models/yoloe/). See the [Google OWLv2 model card](https://huggingface.co/google/owlv2-base-patch16-ensemble), [OpenCLIP license](https://github.com/mlfoundations/open_clip/blob/main/LICENSE) and [OpenAI CLIP license](https://github.com/openai/CLIP/blob/main/LICENSE). The accompanying `benchmark_results.json` records source URLs, hashes, package versions, prompts and full-precision metrics.
