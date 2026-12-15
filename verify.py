"""Check all published adapters after git lfs pull. Requires Python 3.11+."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent / "weights"
files = set()
for manifest in sorted(root.glob("*/SHA256SUMS")):
    for row in manifest.read_text().splitlines():
        digest, name = row.split(maxsplit=1)
        path = manifest.parent / name
        with path.open("rb") as stream:
            if stream.read(40).startswith(b"version https://git-lfs"):
                raise SystemExit(f"Run git lfs pull first: {path}")
            stream.seek(0)
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise SystemExit(f"SHA256 mismatch: {path}")
        files.add(path)
models = set(root.rglob("adapter_model.safetensors"))
if not models or files != models | {p.with_name("adapter_config.json") for p in models}:
    raise SystemExit("Check manifest coverage and adapter pairs")
print(f"Verified {len(models)} adapters and configurations")
