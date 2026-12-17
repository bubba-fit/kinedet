#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bubba Fit
"""Export KineDet (KD) kd-gym-tiny-640 ONNX to Android LiteRT / TFLite (.tflite) via onnx2tf.

By default, ``onnx2tf`` writes both ``*_float32.tflite`` and ``*_float16.tflite``
artifacts into ``--out``. Always verify output numerical parity on your target
device or delegate before shipping FP16 builds.

Requires:
    pip install onnx2tf tensorflow tf_keras onnx-graphsurgeon sng4onnx

Usage:
    python scripts/export_tflite.py kd-gym-tiny-640.onnx --out exports/tflite
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx_model", type=Path, help="Path to kd-gym-tiny-640.onnx")
    parser.add_argument("--out", type=Path, default=Path("exports/tflite"), help="Output directory")
    parser.add_argument(
        "--check-accuracy",
        action="store_true",
        help="Run onnx2tf ONNX-vs-TFLite numerical accuracy verification (-cotof)",
    )
    args = parser.parse_args(argv)

    if not args.onnx_model.is_file():
        raise SystemExit(f"ONNX model not found: {args.onnx_model}")
    if shutil.which("onnx2tf") is None:
        raise SystemExit("onnx2tf not found. Install with: pip install onnx2tf tensorflow tf_keras")

    args.out.mkdir(parents=True, exist_ok=True)
    cmd = [
        "onnx2tf",
        "-i",
        str(args.onnx_model),
        "-o",
        str(args.out),
        "-ois",
        "image:1,3,640,640",
        "--non_verbose",
    ]
    if args.check_accuracy:
        cmd.append("-cotof")
    print("Running:", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(rc)

    tflites = sorted(args.out.glob("*.tflite"))
    if not tflites:
        raise SystemExit(f"onnx2tf exited 0 but produced no .tflite files in {args.out}")
    for path in tflites:
        print(f"Generated {path} ({path.stat().st_size:,} bytes, sha256={sha256_file(path)})")


if __name__ == "__main__":
    main()
