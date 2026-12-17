#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bubba Fit
"""Reproducible Apple Silicon Core ML FP32 latency & PyTorch/ONNX parity benchmark."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_coreml as coreml_exporter


def chip_name() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or platform.machine()


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yolox_repo", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--onnx", type=Path, required=True, help="Path to kd-gym-tiny-640.onnx")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path")
    args = parser.parse_args(argv)

    repo = coreml_exporter.verify_yolox_repo(args.yolox_repo, allow_dirty=False)
    sys.path.insert(0, str(repo))
    from yolox.exp import get_exp

    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    exp = get_exp(str(repo / "exps/default/yolox_tiny.py"), None)
    exp.num_classes = len(coreml_exporter.CLASSES)
    model = exp.get_model()
    model.load_state_dict(weights["model"], strict=True)
    model.head.decode_in_inference = False
    model.eval()

    class RGBInput(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, rgb):
            return self.net(torch.cat((rgb[:, 2:3], rgb[:, 1:2], rgb[:, :1]), dim=1))

    wrapper = RGBInput(model).eval()
    rng = np.random.default_rng(20261216)
    probe_u8 = rng.integers(0, 256, size=(640, 640, 3), dtype=np.uint8)
    probe_f32 = np.ascontiguousarray(probe_u8.transpose(2, 0, 1)[None].astype(np.float32))
    pil_img = Image.fromarray(probe_u8, mode="RGB")

    with torch.no_grad():
        ref_pt = wrapper(torch.from_numpy(probe_f32)).numpy()

    ort_sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    ref_onnx = ort_sess.run(["predictions"], {"image": probe_f32})[0]
    onnx_diff = np.abs(ref_pt - ref_onnx)

    with tempfile.TemporaryDirectory(prefix="kinedet-coreml-bench-") as tmp:
        pkg = Path(tmp) / "KDGymTiny640.mlpackage"
        coreml_exporter.main([str(repo), str(args.checkpoint), "--output", str(pkg)])
        pkg_bytes = sum(p.stat().st_size for p in pkg.rglob("*") if p.is_file())
        ml = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.ALL)

        for _ in range(args.warmup):
            _ = ml.predict({"image": pil_img})

        times_ms = []
        last_out = None
        for _ in range(args.iters):
            t0 = time.perf_counter()
            last_out = ml.predict({"image": pil_img})["predictions"]
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        coreml_diff = np.abs(ref_pt - np.asarray(last_out, dtype=np.float32))

    times = np.asarray(times_ms, dtype=np.float64)
    result = {
        "device": chip_name(),
        "os": f"{platform.system()} {platform.mac_ver()[0]}",
        "note": "Desktop/iPad Apple Silicon measurement via coremltools MLModel.predict (ComputeUnit.ALL). Phone NPU timings require physical iPhone measurement.",
        "compute_units": "ALL",
        "precision": "FLOAT32",
        "input_size": 640,
        "warmup_iters": args.warmup,
        "timed_iters": args.iters,
        "mlpackage_bytes": pkg_bytes,
        "mlpackage_mb": round(pkg_bytes / 1_000_000.0, 2),
        "checkpoint_sha256": coreml_exporter.sha256_path(args.checkpoint),
        "onnx_sha256": coreml_exporter.sha256_path(args.onnx),
        "latency_ms": {
            "median": round(float(np.median(times)), 2),
            "mean": round(float(np.mean(times)), 2),
            "p90": round(float(np.percentile(times, 90)), 2),
            "p95": round(float(np.percentile(times, 95)), 2),
            "min": round(float(np.min(times)), 2),
            "max": round(float(np.max(times)), 2),
        },
        "parity_vs_pytorch_fp32": {
            "coreml_max_abs_err": float(f"{coreml_diff.max():.6e}"),
            "coreml_mean_abs_err": float(f"{coreml_diff.mean():.6e}"),
            "onnx_max_abs_err": float(f"{onnx_diff.max():.6e}"),
            "onnx_mean_abs_err": float(f"{onnx_diff.mean():.6e}"),
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "coremltools": ct.__version__,
            "onnxruntime": ort.__version__,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
