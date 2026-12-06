from pathlib import Path
import hashlib, json, struct
root = Path(__file__).resolve().parent
rows = (root / "SHA256SUMS").read_text().splitlines()
assert len(rows) == 4
for row in rows:
    digest, name = row.split()
    path = root / name
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest, name
        f.seek(0)
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    header.pop("__metadata__", None)
    assert len(header) == 392
    assert json.loads(path.with_name("adapter_config.json").read_text())["r"] == 16
    print("PASS", name)
