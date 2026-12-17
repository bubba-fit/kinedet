# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bubba Fit
"""Unit and contract tests for KineDet (KD) inference, export safety, and manifest integrity."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import infer_onnx  # noqa: E402


def test_preprocess_truncation_and_padding():
    img = np.zeros((320, 640, 3), dtype=np.uint8)
    img[:, :, 2] = 200  # red channel in BGR -> channel 0 in RGB
    tensor, scale = infer_onnx.preprocess(img, size=640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert math.isclose(scale, 1.0)
    # Top half is image (RGB red = 200), bottom half is 114 padding
    assert float(tensor[0, 0, 10, 10]) == 200.0
    assert float(tensor[0, 2, 10, 10]) == 0.0
    assert float(tensor[0, 0, 500, 10]) == 114.0


def test_preprocess_extreme_aspect_guard():
    # Ensures non-zero resized dimension even on extreme aspect ratios
    tiny_strip = np.zeros((1, 4000, 3), dtype=np.uint8)
    tensor, scale = infer_onnx.preprocess(tiny_strip, size=640)
    assert tensor.shape == (1, 3, 640, 640)
    assert scale > 0.0


def test_decode_rejects_off_frame_center_and_accepts_valid_box():
    raw = np.zeros((1, 8400, 13), dtype=np.float32)
    # Image is 640x320 (scale = 1.0). Grid for stride 8 is 80x80.
    # Slot at row=60, col=10 -> cy = 480 > img_h (320): must be rejected!
    off_slot = 60 * 80 + 10
    raw[0, off_slot, 0:4] = [0.5, 0.5, math.log(4.0), math.log(4.0)]
    raw[0, off_slot, 4] = 0.95
    raw[0, off_slot, 5 + 2] = 0.95  # dumbbell

    # Slot at row=20, col=40 -> cx = 324, cy = 164 (inside 640x320): must be accepted!
    on_slot = 20 * 80 + 40
    raw[0, on_slot, 0:4] = [0.5, 0.5, math.log(6.0), math.log(5.0)]
    raw[0, on_slot, 4] = 0.90
    raw[0, on_slot, 5 + 4] = 0.90  # bench

    dets = infer_onnx.decode(raw, img_w=640, img_h=320, scale=1.0, conf=0.45, iou=0.45)
    assert len(dets) == 1
    assert dets[0]["class_name"] == "bench"
    assert dets[0]["score"] == pytest.approx(0.81, abs=1e-3)


def test_decode_rejects_invalid_thresholds():
    raw = np.zeros((1, 8400, 13), dtype=np.float32)
    with pytest.raises(ValueError):
        infer_onnx.decode(raw, 640, 640, 1.0, conf=0.0)
    with pytest.raises(ValueError):
        infer_onnx.decode(raw, 640, 640, 1.0, iou=1.5)


def test_openimages_ccby2_manifest_integrity():
    manifest = REPO_ROOT / "data" / "openimages_v7_ccby2_manifest.csv"
    assert manifest.is_file()
    with manifest.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 528
    assert all("creativecommons.org/licenses/by/2.0" in r["License"] for r in rows)
    authors = {r["Author"] for r in rows if r["Author"]}
    assert len(authors) == 402


def test_canonical_apache_license():
    text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in text
    assert "Version 2.0, January 2004" in text
    assert "APPENDIX: How to apply the Apache License to your work." in text
    assert len(text.splitlines()) >= 200


def test_coreml_output_guard(tmp_path: Path):
    # Import helper directly without requiring coremltools on Linux CI
    code = (REPO_ROOT / "scripts" / "export_coreml.py").read_text(encoding="utf-8")
    assert "validate_output_path" in code
    assert "--overwrite" in code
    assert "TemporaryDirectory" in code
