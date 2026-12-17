# Contributing to KineDet (`KD`)

Thank you for your interest in improving KineDet!

## Highest-Impact Ways to Contribute (v0.2 Roadmap)

1. **Public, permissively licensed gym photography (CC0 / CC BY 2.0 / CC BY 4.0):**
   - Diverse gym lighting and backgrounds for our weak v0.1 classes: `kettlebell`, `cable_handle`, `pull_up_bar`, and `barbell_endcap`.
   - Hard-negative gym/room scenes (cardio machines, empty rooms, outdoor parks, people without weights).
   - Please avoid identifiable faces/bystanders or include explicit release documentation.
2. **Public hand-labeled evaluation splits:**
   - Helping curate and double-verify a public CC BY test split so anyone can reproduce real-world benchmarks locally.
3. **Runtime & mobile deployment optimizations:**
   - Verified iOS Core ML (iPhone NPU), Android LiteRT/TFLite, TensorRT, or WebGPU/ONNX Runtime Web benchmarks with reproducible harnesses.
4. **New sports & kinematic classes:**
   - Proposals for future model families (basketball, golf, baseball, football) with clear geometric anchor definitions.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pytest
pytest
```

## Pull Request Guidelines

- Keep all contributed code compatible with **Apache-2.0** and include `# SPDX-License-Identifier: Apache-2.0` at the top of new scripts.
- Do not commit large binary weights (`.onnx`, `.pth`, `.mlpackage`, `.tflite`) into git history; model binaries belong in GitHub Releases and Hugging Face.
- Never commit private personal media, credentials, or unverified-license third-party images.
- Ensure `pytest` passes cleanly before opening a PR.

## License

By contributing to KineDet, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
