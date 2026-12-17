#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bubba Fit
"""Export KineDet (KD) kd-gym-tiny-640 PyTorch checkpoint (.pth) to Core ML (.mlpackage, FP32).

Safety guarantees:
- Requires an explicit ``.mlpackage`` destination path.
- Refuses to overwrite an existing destination unless ``--overwrite`` is passed.
- Verifies the Megvii YOLOX checkout matches the pinned Apache-2.0 commit and is clean
  (unless ``--allow-dirty`` is explicitly passed).
- Writes into a temporary sibling package first and moves it into place only after conversion
  and deterministic serialization succeed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import coremltools as ct
import numpy as np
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


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()


def validate_output_path(output: Path, overwrite: bool) -> Path:
    resolved = output.resolve()
    if resolved.suffix != ".mlpackage":
        raise ValueError(f"--output must end with '.mlpackage', got: {output}")
    if resolved.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (pass --overwrite to replace): {resolved}")
    return resolved


def verify_yolox_repo(repo: Path, allow_dirty: bool = False) -> Path:
    resolved = repo.resolve()
    if not (resolved / ".git").exists():
        raise ValueError(f"Not a git checkout: {resolved}")
    rev = subprocess.check_output(["git", "-C", str(resolved), "rev-parse", "HEAD"], text=True).strip()
    if rev != REVISION:
        raise ValueError(f"Expected YOLOX revision {REVISION}, got {rev}")
    if not allow_dirty:
        dirty = subprocess.check_output(["git", "-C", str(resolved), "status", "--porcelain"], text=True).strip()
        if dirty:
            raise ValueError(
                f"YOLOX checkout at {resolved} has uncommitted changes. "
                "Use a clean checkout or pass --allow-dirty."
            )
    return resolved


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yolox_repo", type=Path, help=f"Clean Megvii YOLOX checkout at {REVISION}")
    parser.add_argument("checkpoint", type=Path, help="Path to kd-gym-tiny-640.pth")
    parser.add_argument("--output", type=Path, default=Path("KDGymTiny640.mlpackage"))
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing .mlpackage destination")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow importing from a modified YOLOX checkout")
    args = parser.parse_args(argv)

    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    try:
        output_path = validate_output_path(args.output, overwrite=args.overwrite)
        repo = verify_yolox_repo(args.yolox_repo, allow_dirty=args.allow_dirty)
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from exc

    sys.path.insert(0, str(repo))
    from yolox.exp import get_exp

    ckpt_sha = sha256_path(args.checkpoint)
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

    sample = torch.zeros(1, 3, SIZE, SIZE, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(RGBInput(model).eval(), sample)
        assert tuple(traced(sample).shape) == (1, 8400, 13)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".kinedet-coreml-", dir=str(output_path.parent)) as tmp:
        staged = Path(tmp) / output_path.name
        ml = ct.convert(
            traced,
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT32,
            skip_model_load=True,
            inputs=[ct.ImageType(name="image", shape=sample.shape, color_layout=ct.colorlayout.RGB)],
            outputs=[ct.TensorType(name="predictions", dtype=np.float32)],
        )
        ml.author = "Bubba Fit, based on Megvii YOLOX-Tiny"
        ml.license = "Apache-2.0"
        ml.short_description = (
            "RGB 640x640, top-left 114 letterbox. YOLOX-Tiny strides 8/16/32, xywh deltas and probabilities."
        )
        ml.user_defined_metadata.update(
            {
                "arch": "yolox_tiny",
                "inputSize": str(SIZE),
                "sourceRevision": REVISION,
                "checkpointSHA256": ckpt_sha,
                "classes": ",".join(CLASSES),
            }
        )
        ml.user_defined_metadata.pop("com.github.apple.coremltools.conversion_date", None)
        ml.save(str(staged))

        mpath = staged / "Manifest.json"
        manifest = json.loads(mpath.read_bytes())
        entries = manifest["itemInfoEntries"]
        source = f"https://github.com/Megvii-BaseDetection/YOLOX/tree/{REVISION}"
        ids = {k: str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}#fp32#{v['path']}")) for k, v in entries.items()}
        manifest["rootModelIdentifier"] = ids[manifest["rootModelIdentifier"]]
        manifest["itemInfoEntries"] = {ids[k]: v for k, v in entries.items()}
        mpath.write_text(json.dumps(manifest, sort_keys=True, indent=4) + "\n")
        spec = staged / "Data/com.apple.CoreML/model.mlmodel"
        spec.write_bytes(ml.get_spec().SerializeToString(deterministic=True))
        spec.chmod(0o644)

        if output_path.exists():
            shutil.rmtree(output_path)
        shutil.move(str(staged), str(output_path))

    print(f"Exported {output_path} ({sha256_path(output_path)})")


if __name__ == "__main__":
    main()
