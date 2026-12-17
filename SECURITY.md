# Security Policy

## Reporting a Vulnerability

If you discover a security issue in KineDet's code, model loading/export scripts, or released model artifacts (for example, unsafe deserialization, path traversal, or tampered checksums), please report it privately rather than opening a public issue:

- Use GitHub's private vulnerability reporting on `bubba-fit/kinedet` (**Security → Advisories → Report a vulnerability**).

## Model Integrity Verification

Always verify downloaded model weights against [`weights/SHA256SUMS`](weights/SHA256SUMS) before running inference or export:

```bash
sha256sum -c weights/SHA256SUMS
```

When loading `.pth` checkpoints in PyTorch, KineDet scripts pass `weights_only=True` by default to prevent arbitrary pickle execution.
