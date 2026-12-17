#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bubba Fit
"""Export KineDet (KD) kd-gym-tiny-640 PyTorch checkpoint (.pth) to canonical ONNX (opset 17)
and verify numerical parity against PyTorch eager execution.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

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
SIZE = 640


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yolox_repo", type=Path, help=f"Clean Megvii YOLOX checkout at {REVISION}")
    parser.add_argument("checkpoint", type=Path, help="Path to kd-gym-tiny-640.pth")
    parser.add_argument("--output", type=Path, default=Path("kd-gym-tiny-640.onnx"))
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow importing from a modified YOLOX checkout")
    args = parser.parse_args(argv)

    repo = args.yolox_repo.resolve()
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if rev != REVISION:
        raise SystemExit(f"Expected YOLOX revision {REVISION}, got {rev}")
    if not args.allow_dirty:
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
        if dirty:
            raise SystemExit("YOLOX checkout has uncommitted changes (pass --allow-dirty to override)")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    sys.path.insert(0, str(repo))
    from yolox.exp import get_exp

    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    exp = get_exp(str(repo / "exps/default/yolox_tiny.py"), None)
    exp.num_classes = len(CLASSES)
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
    probe = rng.uniform(0.0, 255.0, size=(1, 3, SIZE, SIZE)).astype(np.float32)
    sample = torch.from_numpy(probe)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        ref = wrapper(sample).numpy()
        torch.onnx.export(
            wrapper,
            sample,
            str(args.output),
            opset_version=args.opset,
            input_names=["image"],
            output_names=["predictions"],
            do_constant_folding=True,
        )

    proto = onnx.load(str(args.output))
    onnx.checker.check_model(proto)
    sess = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    out = sess.run(["predictions"], {"image": probe})[0]
    diff = np.abs(ref - out)
    max_err = float(diff.max())
    mean_err = float(diff.mean())
    print(
        f"Exported {args.output} ({args.output.stat().st_size:,} bytes, sha256={sha256_file(args.output)})\n"
        f"PyTorch vs ONNX parity: max_abs_err={max_err:.6e}, mean_abs_err={mean_err:.6e}"
    )


if __name__ == "__main__":
    main()
