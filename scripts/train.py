#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bubba Fit
# Portions adapted from YOLOX, Copyright (c) Megvii Inc. All rights reserved.
"""Reproducible YOLOX-Tiny 640 training & fine-tuning script for KineDet (KD).

Trains or fine-tunes an 8-class ``kd-gym-tiny-640`` checkpoint on any COCO-format
training and validation dataset (for example, procedural Blender renders from
``scripts/generate_synthetic_blender.py`` combined with CC BY 2.0 real gym photos).

Matches the v0.1 training recipe:
- Architecture: Megvii YOLOX-Tiny (pinned rev ``6ddff4824372906469a7fae2dc3206c7aa4bbaee``)
- Input: 640x640 BGR [0..255], top-left aspect-preserving resize + 114 padding
- Optimizer: AdamW with differential learning rates (backbone 3e-4, neck/head 1.5e-3)
- Schedule: 3-epoch linear warmup + cosine decay to 5% floor
- Stabilization: ModelEMA (``0.9995 * (1 - exp(-updates / 1000))``) + grad clip 10
- Augmentation: Mosaic + horizontal flip + affine scale/HSV for epochs 1..45,
  followed by a 15-epoch no-mosaic L1 refinement tail (epochs 46..60).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REVISION = "6ddff4824372906469a7fae2dc3206c7aa4bbaee"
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
INPUT_SIZE = 640
MAX_LABELS = 120


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_coco_records(ann_path: Path, images_dir: Path) -> list[dict]:
    raw = json.loads(ann_path.read_text(encoding="utf-8"))
    cat_id_to_idx = {}
    for cat in raw.get("categories", []):
        if cat["name"] in CLASSES:
            cat_id_to_idx[cat["id"]] = CLASSES.index(cat["name"])
    anns_by_img: dict[int, list[list[float]]] = {}
    for ann in raw.get("annotations", []):
        cls_idx = cat_id_to_idx.get(ann["category_id"])
        if cls_idx is None:
            continue
        x, y, w, h = ann["bbox"]
        if w <= 1.0 or h <= 1.0:
            continue
        anns_by_img.setdefault(ann["image_id"], []).append([float(cls_idx), x, y, x + w, y + h])

    records = []
    for img in raw.get("images", []):
        path = images_dir / img["file_name"]
        if not path.is_file():
            raise SystemExit(f"Missing image referenced by {ann_path}: {path}")
        boxes = np.asarray(anns_by_img.get(img["id"], []), dtype=np.float32)
        if boxes.size == 0:
            boxes = np.zeros((0, 5), dtype=np.float32)
        records.append({"path": path, "boxes": boxes})
    if not records:
        raise SystemExit(f"No images found in {ann_path}")
    return records


def letterbox_bgr(bgr: np.ndarray, boxes: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, np.ndarray]:
    h, w = bgr.shape[:2]
    scale = min(size / float(h), size / float(w))
    nh = max(1, min(size, int(h * scale)))
    nw = max(1, min(size, int(w * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    out_boxes = boxes.copy()
    if len(out_boxes):
        out_boxes[:, 1:5] *= scale
        out_boxes[:, [1, 3]] = np.clip(out_boxes[:, [1, 3]], 0.0, float(nw))
        out_boxes[:, [2, 4]] = np.clip(out_boxes[:, [2, 4]], 0.0, float(nh))
        valid = (out_boxes[:, 3] - out_boxes[:, 1] > 2.0) & (out_boxes[:, 4] - out_boxes[:, 2] > 2.0)
        out_boxes = out_boxes[valid]
    return canvas, out_boxes


def augment_hsv(bgr: np.ndarray, hgain: float = 5.0, sgain: float = 30.0, vgain: float = 30.0) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-hgain, hgain)) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] + random.uniform(-sgain, sgain), 0.0, 255.0)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + random.uniform(-vgain, vgain), 0.0, 255.0)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


class GymCocoDataset(Dataset):
    def __init__(self, records: list[dict], size: int = INPUT_SIZE, mosaic_prob: float = 0.45):
        self.records = records
        self.size = size
        self.mosaic_prob = mosaic_prob
        self.enable_mosaic = True

    def __len__(self) -> int:
        return len(self.records)

    def _load_single(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        rec = self.records[idx]
        bgr = cv2.imread(str(rec["path"]))
        if bgr is None:
            raise RuntimeError(f"Failed to read {rec['path']}")
        return letterbox_bgr(bgr, rec["boxes"], self.size)

    def _load_mosaic(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        half = self.size // 2
        indices = [idx] + [random.randrange(len(self.records)) for _ in range(3)]
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        all_boxes = []
        offsets = ((0, 0), (half, 0), (0, half), (half, half))
        for tile_idx, (ox, oy) in zip(indices, offsets):
            rec = self.records[tile_idx]
            bgr = cv2.imread(str(rec["path"]))
            if bgr is None:
                continue
            tile, boxes = letterbox_bgr(bgr, rec["boxes"], half)
            canvas[oy : oy + half, ox : ox + half] = tile
            if len(boxes):
                boxes[:, [1, 3]] += ox
                boxes[:, [2, 4]] += oy
                all_boxes.append(boxes)
        merged = np.concatenate(all_boxes, axis=0) if all_boxes else np.zeros((0, 5), dtype=np.float32)
        return canvas, merged

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.enable_mosaic and random.random() < self.mosaic_prob and len(self.records) >= 4:
            img, boxes = self._load_mosaic(idx)
        else:
            img, boxes = self._load_single(idx)

        if random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1, :])
            if len(boxes):
                x1 = self.size - boxes[:, 3]
                x2 = self.size - boxes[:, 1]
                boxes[:, 1] = x1
                boxes[:, 3] = x2

        img = augment_hsv(img, hgain=3.0 if not self.enable_mosaic else 5.0,
                          sgain=15.0 if not self.enable_mosaic else 30.0,
                          vgain=15.0 if not self.enable_mosaic else 30.0)

        # Convert [cls, x1, y1, x2, y2] -> YOLOX target [cls, cx, cy, w, h]
        padded = np.zeros((MAX_LABELS, 5), dtype=np.float32)
        if len(boxes):
            boxes = boxes[:MAX_LABELS]
            cx = 0.5 * (boxes[:, 1] + boxes[:, 3])
            cy = 0.5 * (boxes[:, 2] + boxes[:, 4])
            bw = np.maximum(1.0, boxes[:, 3] - boxes[:, 1])
            bh = np.maximum(1.0, boxes[:, 4] - boxes[:, 2])
            padded[: len(boxes), 0] = boxes[:, 0]
            padded[: len(boxes), 1] = cx
            padded[: len(boxes), 2] = cy
            padded[: len(boxes), 3] = bw
            padded[: len(boxes), 4] = bh

        tensor = torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32))
        return tensor, torch.from_numpy(padded)


def lr_factor(step: int, total_steps: int, warmup_steps: int, floor: float = 0.05) -> float:
    if step <= warmup_steps:
        return max(1e-3, float(step) / float(max(1, warmup_steps)))
    phase = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * phase))


def load_pretrained_compatible(model: torch.nn.Module, ckpt_path: Path) -> tuple[int, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt.get("model", ckpt)
    target = model.state_dict()
    loaded = {}
    skipped = 0
    for k, v in state.items():
        if k in target and target[k].shape == v.shape:
            loaded[k] = v
        else:
            skipped += 1
    model.load_state_dict(loaded, strict=False)
    return len(loaded), skipped


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolox-repo", type=Path, required=True, help=f"Megvii YOLOX checkout at {REVISION}")
    parser.add_argument("--train-json", type=Path, required=True, help="COCO JSON for training")
    parser.add_argument("--train-images", type=Path, required=True, help="Image root for training")
    parser.add_argument("--weights", type=Path, default=None, help="Optional initial weights (yolox_tiny.pth or kd-gym-tiny-640.pth)")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/kd-gym-tiny-640"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--no-aug-epochs", type=int, default=15, help="Final epochs with no mosaic + L1 loss")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--backbone-lr", type=float, default=3e-4)
    parser.add_argument("--head-lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    repo = args.yolox_repo.resolve()
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if rev != REVISION:
        raise SystemExit(f"Expected YOLOX revision {REVISION}, got {rev}")
    if not args.allow_dirty:
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
        if dirty:
            raise SystemExit("YOLOX checkout has uncommitted changes (pass --allow-dirty to override)")

    set_seed(args.seed)
    sys.path.insert(0, str(repo))
    from yolox.exp import get_exp
    from yolox.utils.ema import ModelEMA

    exp = get_exp(str(repo / "exps/default/yolox_tiny.py"), None)
    exp.num_classes = len(CLASSES)
    model = exp.get_model()
    if args.weights is not None:
        loaded, skipped = load_pretrained_compatible(model, args.weights)
        print(f"Loaded {loaded} matching tensors from {args.weights} (skipped {skipped} mismatched head tensors)")

    device = torch.device(args.device)
    model.to(device)
    model.train()

    trunk = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.backbone.")]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.backbone.")]
    optimizer = torch.optim.AdamW(
        [{"params": trunk, "lr": args.backbone_lr}, {"params": rest, "lr": args.head_lr}],
        weight_decay=5e-4,
    )
    ema = ModelEMA(model, decay=0.9995)
    ema.decay = lambda u: 0.9995 * (1.0 - math.exp(-u / 1000.0))

    records = load_coco_records(args.train_json, args.train_images)
    dataset = GymCocoDataset(records, size=INPUT_SIZE)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(records) >= args.batch_size,
    )

    total_steps = max(1, args.epochs * max(1, len(loader)))
    warmup_steps = min(total_steps, 3 * max(1, len(loader)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        tail_mode = epoch > (args.epochs - args.no_aug_epochs)
        dataset.enable_mosaic = not tail_mode
        model.head.use_l1 = tail_mode
        running_loss = 0.0
        batches = 0

        for imgs, targets in loader:
            step += 1
            mult = lr_factor(step, total_steps, warmup_steps)
            optimizer.param_groups[0]["lr"] = args.backbone_lr * mult
            optimizer.param_groups[1]["lr"] = args.head_lr * mult

            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(imgs, targets)
            loss = outputs["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            ema.update(model)

            running_loss += float(loss.detach().cpu())
            batches += 1

        avg_loss = running_loss / max(1, batches)
        dt = time.monotonic() - t0
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"tail_l1={tail_mode} | lr_head={optimizer.param_groups[1]['lr']:.6f} | {dt:.1f}s",
            flush=True,
        )

        ckpt_payload = {
            "epoch": epoch,
            "arch": "yolox_tiny",
            "classes": list(CLASSES),
            "input_size": INPUT_SIZE,
            "model": {k: v.detach().cpu() for k, v in ema.ema.state_dict().items()},
        }
        torch.save(ckpt_payload, args.output_dir / "latest.pth")

    final_path = args.output_dir / "kd-gym-tiny-640-trained.pth"
    torch.save(ckpt_payload, final_path)
    print(f"Saved trained EMA checkpoint to {final_path}")


if __name__ == "__main__":
    main()
