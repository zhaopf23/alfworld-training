"""Fetch and verify the exact Qwen base weights used on AutoDL."""

import argparse
import fcntl
import hashlib
import subprocess
from pathlib import Path


BUNDLE = Path(__file__).resolve().parents[1]
MODEL_DIR = BUNDLE / "assets/Qwen2.5-1.5B-Instruct"
WEIGHT_NAME = "model.safetensors"
WEIGHT_SIZE = 3_087_467_144
SOURCE = (
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/"
    "989aa7980e4cf806f80c7fef2b1adb7bc71aa306/model.safetensors?download=true"
)


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE, help="URL for the same pinned model file")
    args = parser.parse_args()
    checksums = {}
    for row in (BUNDLE / "autodl/base-model.sha256").read_text().splitlines():
        digest, name = row.split(maxsplit=1)
        checksums[name] = digest
    expected = checksums.pop(WEIGHT_NAME)
    for name, digest in checksums.items():
        verify(MODEL_DIR / name, digest)

    target = MODEL_DIR / WEIGHT_NAME
    partial = target.with_suffix(".safetensors.part")
    with (MODEL_DIR / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            verify(target, expected)
        else:
            if not partial.is_file() or partial.stat().st_size < WEIGHT_SIZE:
                subprocess.run(
                    [
                        "curl", "--fail", "--location", "--retry", "2",
                        "--connect-timeout", "15", "--speed-time", "60", "--speed-limit", "4096",
                        "--continue-at", "-", "--output", str(partial), args.source,
                    ],
                    check=True,
                )
            verify(partial, expected)
            partial.replace(target)
    print(f"Verified model and tokenizer in {MODEL_DIR}")


if __name__ == "__main__":
    main()
