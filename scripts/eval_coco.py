#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bubba Fit
"""Evaluate a KineDet ONNX model on any COCO-formatted dataset (8 gym equipment classes).

Computes official pycocotools mAP@0.50, mAP@0.50:0.95, per-class AP@0.50, and
empty-frame false-positive counts at confidence thresholds 0.45 and 0.30.

Requires:
    pip install -r requirements.txt pycocotools
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer_onnx import CLASSES, decode, preprocess, resolve_model_path


def evaluate_coco(
    model_path: Path,
    ann_path: Path,
    images_dir: Path,
    provider: str = "CPUExecutionProvider",
    conf_eval: float = 0.001,
    iou_nms: float = 0.45,
    max_det: int = 24,
) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(ann_path))

    name_to_cat_id = {cat["name"]: cat["id"] for cat in coco_gt.loadCats(coco_gt.getCatIds())}
    missing_classes = [c for c in CLASSES if c not in name_to_cat_id]
    if missing_classes:
        raise SystemExit(f"Annotation file is missing expected KineDet categories: {missing_classes}")
    class_idx_to_cat_id = [name_to_cat_id[c] for c in CLASSES]

    sess = ort.InferenceSession(str(model_path), providers=[provider])
    img_ids = sorted(coco_gt.getImgIds())
    coco_results: list[dict] = []
    empty_img_ids: set[int] = set()
    fp_045_frames = 0
    fp_030_frames = 0
    fp_045_boxes = 0
    fp_030_boxes = 0
    times_ms: list[float] = []

    for img_id in img_ids:
        info = coco_gt.loadImgs([img_id])[0]
        img_path = images_dir / info["file_name"]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise SystemExit(f"Could not read image: {img_path}")
        h, w = bgr.shape[:2]
        tensor, scale = preprocess(bgr)
        t0 = time.perf_counter()
        raw = sess.run(["predictions"], {"image": tensor})[0]
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        dets = decode(raw, w, h, scale, conf=conf_eval, iou=iou_nms, max_det=max_det)

        anns = coco_gt.getAnnIds(imgIds=[img_id])
        if not anns:
            empty_img_ids.add(img_id)
            b45 = [d for d in dets if d["score"] >= 0.45]
            b30 = [d for d in dets if d["score"] >= 0.30]
            if b45:
                fp_045_frames += 1
                fp_045_boxes += len(b45)
            if b30:
                fp_030_frames += 1
                fp_030_boxes += len(b30)

        for d in dets:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            coco_results.append(
                {
                    "image_id": int(img_id),
                    "category_id": int(class_idx_to_cat_id[d["class_id"]]),
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "score": float(d["score"]),
                }
            )

    per_class_ap50: dict[str, float | None] = {}
    if coco_results:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(coco_results)
            ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
            ev.params.catIds = class_idx_to_cat_id
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        map_50_95 = float(ev.stats[0]) * 100.0
        map_50 = float(ev.stats[1]) * 100.0
        # precision shape: [T, R, K, A, M], T=0 is IoU 0.50, A=0 is all, M=2 is maxDets=100
        prec = ev.eval["precision"][0, :, :, 0, 2]
        for idx, cname in enumerate(CLASSES):
            vals = prec[:, idx]
            valid = vals[vals > -1]
            per_class_ap50[cname] = round(float(valid.mean()) * 100.0, 2) if valid.size else None
    else:
        map_50 = 0.0
        map_50_95 = 0.0
        per_class_ap50 = {c: 0.0 for c in CLASSES}

    return {
        "model": str(model_path),
        "annotations": str(ann_path),
        "images_evaluated": len(img_ids),
        "empty_images": len(empty_img_ids),
        "mAP50": round(map_50, 2),
        "mAP50_95": round(map_50_95, 2),
        "per_class_AP50": per_class_ap50,
        "empty_fp_at_0_45_frames": fp_045_frames,
        "empty_fp_at_0_45_boxes": fp_045_boxes,
        "empty_fp_at_0_30_frames": fp_030_frames,
        "empty_fp_at_0_30_boxes": fp_030_boxes,
        "median_inference_ms": round(float(np.median(times_ms)), 2) if times_ms else 0.0,
    }


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="Path to COCO JSON annotations")
    parser.add_argument("--images", type=Path, required=True, help="Directory containing image files")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to kd-gym-tiny-640.onnx (if omitted, auto-downloads from Hugging Face)",
    )
    parser.add_argument("--provider", default="CPUExecutionProvider", help="ONNX Runtime provider")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON path to save metrics")
    args = parser.parse_args(argv)

    model_path = resolve_model_path(args.model)
    result = evaluate_coco(model_path, args.annotations, args.images, provider=args.provider)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
