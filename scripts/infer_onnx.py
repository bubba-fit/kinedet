#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bubba Fit
"""Standalone ONNX Runtime inference for KineDet (KD) — kd-gym-tiny-640.

Supports single images and video files (MP4/MOV/AVI/MKV). If ``--model`` is
omitted, automatically downloads ``kd-gym-tiny-640.onnx`` from Hugging Face
(``bubba-fit/kinedet``) via ``huggingface_hub``.

Tensor contract:
- Input ``image``: float32 NCHW ``(1, 3, 640, 640)``, RGB ``[0..255]``,
  aspect-preserving top-left resize padded on right/bottom with ``(114, 114, 114)``.
- Output ``predictions``: float32 ``(1, 8400, 13)`` in YOLOX stride order ``8, 16, 32``
  with raw ``dx, dy, log_w, log_h`` box deltas and sigmoid ``objectness + 8 class probs``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

CLASSES = (
    "barbell_endcap",
    "barbell_shaft",
    "dumbbell",
    "kettlebell",
    "bench",
    "pull_up_bar",
    "cable_handle",
    "plate",
)
# BGR colors for OpenCV visualization
COLORS_BGR = (
    (0, 200, 255),    # barbell_endcap - amber
    (255, 210, 0),    # barbell_shaft  - cyan
    (120, 220, 60),   # dumbbell       - green
    (255, 90, 210),   # kettlebell     - magenta
    (50, 130, 255),   # bench          - orange
    (255, 150, 120),  # pull_up_bar    - periwinkle
    (130, 80, 255),   # cable_handle   - coral
    (255, 170, 70),   # plate          - sky
)
INPUT_SIZE = 640
STRIDES = (8, 16, 32)
MIN_REL_SIZE = 0.003
MAX_REL_SIZE = 1.5
HF_REPO_ID = "bubba-fit/kinedet"
HF_ONNX_FILENAME = "kd-gym-tiny-640.onnx"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def resolve_model_path(model_arg: Path | None) -> Path:
    if model_arg is not None:
        if not model_arg.is_file():
            raise SystemExit(f"Model file not found: {model_arg}")
        return model_arg
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit(
            "Pass --model /path/to/kd-gym-tiny-640.onnx or install huggingface_hub "
            "to auto-download from bubba-fit/kinedet."
        ) from exc
    return Path(hf_hub_download(repo_id=HF_REPO_ID, filename=HF_ONNX_FILENAME))


def preprocess(bgr: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, float]:
    """Aspect-preserving top-left resize with (114, 114, 114) padding, matching benchmark."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected an HxWx3 BGR image array")
    h, w = bgr.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image dimensions: {w}x{h}")
    scale = min(size / float(h), size / float(w))
    nh = max(1, min(size, int(h * scale)))
    nw = max(1, min(size, int(w * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    rgb = canvas[:, :, ::-1].astype(np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]), scale


def nms_classwise(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    iou_thresh: float = 0.45,
    limit: int = 24,
) -> list[int]:
    order = np.argsort(-scores)
    kept: list[int] = []
    for idx in order:
        if len(kept) >= limit:
            break
        b = boxes[idx]
        c = classes[idx]
        suppress = False
        for k in kept:
            if classes[k] != c:
                continue
            a = boxes[k]
            ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
            ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            if union > 0.0 and inter / union > iou_thresh:
                suppress = True
                break
        if not suppress:
            kept.append(int(idx))
    return kept


def decode(
    raw: np.ndarray,
    img_w: int,
    img_h: int,
    scale: float,
    conf: float = 0.45,
    iou: float = 0.45,
    max_det: int = 24,
) -> list[dict]:
    """Decode raw YOLOX predictions matching the benchmark post-processing contract."""
    if not (0.0 < conf <= 1.0):
        raise ValueError(f"conf must be in (0, 1], got {conf}")
    if not (0.0 < iou <= 1.0):
        raise ValueError(f"iou must be in (0, 1], got {iou}")
    if max_det < 1:
        raise ValueError(f"max_det must be >= 1, got {max_det}")
    if img_w <= 0 or img_h <= 0 or scale <= 0.0:
        raise ValueError(f"Invalid geometry: img_w={img_w}, img_h={img_h}, scale={scale}")

    preds = raw[0]
    if preds.shape != (8400, 13):
        raise ValueError(f"Expected predictions shape (8400, 13), got {preds.shape}")

    boxes, scores, class_ids = [], [], []
    row = 0
    for stride in STRIDES:
        grid = INPUT_SIZE // stride
        n = grid * grid
        block = preds[row : row + n]
        row += n
        obj = block[:, 4]
        cls_idx = block[:, 5:].argmax(axis=1)
        cls_prob = block[np.arange(n), 5 + cls_idx]
        score = obj * cls_prob
        mask = score >= conf
        if not mask.any():
            continue
        slots = np.nonzero(mask)[0]
        for slot in slots:
            dx, dy, lw, lh = block[slot, :4]
            cx = (float(dx) + float(slot % grid)) * stride / scale
            cy = (float(dy) + float(slot // grid)) * stride / scale
            # Reject predictions whose centers fall outside the unpadded image frame
            if not (0.0 <= cx <= float(img_w) and 0.0 <= cy <= float(img_h)):
                continue
            bw = math.exp(min(float(lw), 10.0)) * stride / scale
            bh = math.exp(min(float(lh), 10.0)) * stride / scale
            rel_w = bw / float(img_w)
            rel_h = bh / float(img_h)
            if not (MIN_REL_SIZE <= rel_w <= MAX_REL_SIZE and MIN_REL_SIZE <= rel_h <= MAX_REL_SIZE):
                continue
            x1 = max(0.0, min(float(img_w), cx - bw / 2.0))
            y1 = max(0.0, min(float(img_h), cy - bh / 2.0))
            x2 = max(0.0, min(float(img_w), cx + bw / 2.0))
            y2 = max(0.0, min(float(img_h), cy + bh / 2.0))
            if x2 - x1 < 2.0 or y2 - y1 < 2.0:
                continue
            boxes.append([x1, y1, x2, y2])
            scores.append(float(score[slot]))
            class_ids.append(int(cls_idx[slot]))

    if not boxes:
        return []
    boxes_np = np.asarray(boxes, dtype=np.float32)
    scores_np = np.asarray(scores, dtype=np.float32)
    classes_np = np.asarray(class_ids, dtype=np.int32)
    keep = nms_classwise(boxes_np, scores_np, classes_np, iou_thresh=iou, limit=max_det)
    return [
        {
            "class_id": int(classes_np[i]),
            "class_name": CLASSES[int(classes_np[i])],
            "score": round(float(scores_np[i]), 4),
            "bbox_xyxy": [round(float(v), 2) for v in boxes_np[i]],
        }
        for i in keep
    ]


def draw_detections(bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
    vis = bgr.copy()
    thickness = max(2, int(round(min(vis.shape[:2]) / 360)))
    font_scale = max(0.5, min(vis.shape[:2]) / 1100.0)
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        color = COLORS_BGR[det["class_id"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        label = f"{det['class_name']} {det['score']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty = max(th + 8, y1 - 4)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), color, -1)
        cv2.putText(vis, label, (x1 + 4, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (12, 14, 18), 2, cv2.LINE_AA)
    return vis


def run_image(sess: ort.InferenceSession, image_path: Path, conf: float, iou: float, max_det: int, save: Path | None):
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise SystemExit(f"Could not read image: {image_path}")
    h, w = bgr.shape[:2]
    tensor, scale = preprocess(bgr)
    t0 = time.perf_counter()
    raw = sess.run(["predictions"], {"image": tensor})[0]
    ms = (time.perf_counter() - t0) * 1000.0
    detections = decode(raw, w, h, scale, conf=conf, iou=iou, max_det=max_det)

    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        vis = draw_detections(bgr, detections)
        if not cv2.imwrite(str(save), vis):
            raise SystemExit(f"Failed to write output image: {save}")

    print(json.dumps({"image": str(image_path), "inference_ms": round(ms, 2), "detections": detections}, indent=2))


def run_video(sess: ort.InferenceSession, video_path: Path, conf: float, iou: float, max_det: int, save: Path | None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save), fourcc, fps, (w, h))
        if not writer.isOpened():
            cap.release()
            raise SystemExit(f"Failed to open video writer: {save}")

    frames = 0
    total_dets = 0
    times_ms: list[float] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            tensor, scale = preprocess(frame)
            t0 = time.perf_counter()
            raw = sess.run(["predictions"], {"image": tensor})[0]
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            dets = decode(raw, w, h, scale, conf=conf, iou=iou, max_det=max_det)
            frames += 1
            total_dets += len(dets)
            if writer is not None:
                writer.write(draw_detections(frame, dets))
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    med_ms = float(np.median(times_ms)) if times_ms else 0.0
    print(
        json.dumps(
            {
                "video": str(video_path),
                "frames": frames,
                "median_inference_ms": round(med_ms, 2),
                "total_detections": total_dets,
                "saved_to": str(save) if save else None,
            },
            indent=2,
        )
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input image/video path, or legacy '[model.onnx] <image_or_video>' pair",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to kd-gym-tiny-640.onnx (if omitted, auto-downloads from Hugging Face)",
    )
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold in (0, 1] (default: 0.45)")
    parser.add_argument("--iou", type=float, default=0.45, help="Class-wise NMS IoU threshold in (0, 1] (default: 0.45)")
    parser.add_argument("--max-det", type=int, default=24, help="Maximum detections per frame (default: 24)")
    parser.add_argument("--save", type=Path, default=None, help="Optional path to save annotated image or MP4 video")
    parser.add_argument(
        "--provider",
        default="CPUExecutionProvider",
        help="ONNX Runtime execution provider (default: CPUExecutionProvider)",
    )
    args = parser.parse_args(argv)
    if not (0.0 < args.conf <= 1.0):
        parser.error(f"--conf must be in (0, 1], got {args.conf}")
    if not (0.0 < args.iou <= 1.0):
        parser.error(f"--iou must be in (0, 1], got {args.iou}")
    if args.max_det < 1:
        parser.error(f"--max-det must be >= 1, got {args.max_det}")
    if len(args.inputs) == 1:
        args.media = args.inputs[0]
    elif len(args.inputs) == 2 and args.model is None:
        args.model, args.media = args.inputs
    else:
        parser.error("Provide <media_path> (with optional --model) or <model.onnx> <media_path>")
    return args


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    model_path = resolve_model_path(args.model)
    sess = ort.InferenceSession(str(model_path), providers=[args.provider])
    if args.media.suffix.lower() in VIDEO_EXTENSIONS:
        run_video(sess, args.media, conf=args.conf, iou=args.iou, max_det=args.max_det, save=args.save)
    else:
        run_image(sess, args.media, conf=args.conf, iou=args.iou, max_det=args.max_det, save=args.save)


if __name__ == "__main__":
    main()
