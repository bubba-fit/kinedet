#!/usr/bin/env python3
"""Standalone ONNX inference for KineDet (KD) — kd-gym-tiny-640 (YOLOX-Tiny 640, Apache-2.0).

Contract:
- Input tensor `image`: float32 NCHW `(1, 3, 640, 640)`, RGB `[0..255]`,
  aspect-preserving top-left resize padded on right/bottom with `(114, 114, 114)`.
- Output tensor `predictions`: float32 `(1, 8400, 13)` in YOLOX stride order `8, 16, 32`
  with raw `dx, dy, log_w, log_h` box deltas and sigmoid `objectness + 8 class probs`.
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
COLORS = (
    (255, 200, 0),
    (0, 210, 255),
    (60, 220, 120),
    (210, 90, 255),
    (255, 130, 50),
    (120, 150, 255),
    (255, 80, 130),
    (70, 170, 255),
)
INPUT_SIZE = 640
STRIDES = (8, 16, 32)


def preprocess(bgr: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, float]:
    h, w = bgr.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    rgb = canvas[:, :, ::-1].astype(np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]), scale


def nms_classwise(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_thresh: float = 0.45, limit: int = 24):
    order = np.argsort(-scores)
    kept = []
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
            if inter <= 0:
                continue
            union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            if union > 0 and inter / union > iou_thresh:
                suppress = True
                break
        if not suppress:
            kept.append(idx)
    return kept


def decode(raw: np.ndarray, img_w: int, img_h: int, scale: float, conf: float = 0.45, iou: float = 0.45) -> list[dict]:
    preds = raw[0]
    assert preds.shape == (8400, 13), f"Expected (8400, 13), got {preds.shape}"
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
        mask = (obj >= conf) & (score >= conf)
        if not mask.any():
            continue
        slots = np.nonzero(mask)[0]
        for slot in slots:
            dx, dy, lw, lh = block[slot, :4]
            cx = (float(dx) + float(slot % grid)) * stride / scale
            cy = (float(dy) + float(slot // grid)) * stride / scale
            bw = math.exp(float(lw)) * stride / scale
            bh = math.exp(float(lh)) * stride / scale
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
    keep = nms_classwise(boxes_np, scores_np, classes_np, iou_thresh=iou)
    return [
        {
            "class_id": int(classes_np[i]),
            "class_name": CLASSES[int(classes_np[i])],
            "score": round(float(scores_np[i]), 4),
            "bbox_xyxy": [round(float(v), 2) for v in boxes_np[i]],
        }
        for i in keep
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to kd-gym-tiny-640.onnx")
    parser.add_argument("image", type=Path, help="Path to an input image")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold (default: 0.45)")
    parser.add_argument("--iou", type=float, default=0.45, help="Class-wise NMS IoU threshold (default: 0.45)")
    parser.add_argument("--save", type=Path, help="Optional path to save annotated output image")
    args = parser.parse_args()

    bgr = cv2.imread(str(args.image))
    if bgr is None:
        raise SystemExit(f"Could not read image: {args.image}")
    h, w = bgr.shape[:2]
    tensor, scale = preprocess(bgr)
    sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])

    t0 = time.perf_counter()
    raw = sess.run(["predictions"], {"image": tensor})[0]
    ms = (time.perf_counter() - t0) * 1000.0
    detections = decode(raw, w, h, scale, conf=args.conf, iou=args.iou)

    if args.save:
        vis = bgr.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
            color = COLORS[det["class_id"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"{det['class_name']} {det['score']:.2f}"
            cv2.putText(vis, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        cv2.imwrite(str(args.save), vis)

    print(json.dumps({"image": str(args.image), "inference_ms": round(ms, 2), "detections": detections}, indent=2))


if __name__ == "__main__":
    main()
