#!/usr/bin/env python3
"""Export KineDet (KD) kd-gym-tiny-640 ONNX to Android LiteRT / TFLite (.tflite).

Requires:
    pip install onnx2tf tensorflow tf_keras onnx-graphsurgeon sng4onnx

Usage:
    python scripts/export_tflite.py weights/kd-gym-tiny-640.onnx --out exports/tflite
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx_model", type=Path, help="Path to kd-gym-tiny-640.onnx")
    parser.add_argument("--out", type=Path, default=Path("exports/tflite"), help="Output directory")
    parser.add_argument("--fp16", action="store_true", help="Also emit FP16 TFLite (verify parity on your target NPU)")
    args = parser.parse_args()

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
    if not args.fp16:
        cmd.append("-cotof")
    print("Running:", " ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
