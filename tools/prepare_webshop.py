"""Stage the official catalog and build only the requested Lucene index."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from experiment import ROOT, sha256_file

sys.path.insert(0, str(ROOT / "research/verl-agent-study/agent_system/environments/env_package/webshop"))
from simulator import data_paths, index_path

FILES = {
    "items_shuffle_1000.json": "1EgHdxQ_YxqIQlvvq5iKlCrkEKR6-j0Ib",
    "items_ins_v2_1000.json": "1IduG0xl544V_A_jv3tHXC0kyFi7PnyBu",
    "items_shuffle.json": "1A2whVgOO0euk5O13n2iYDM0bQRkkRduB",
    "items_ins_v2.json": "1s2j6NgHljiZzQNL3veZaAiyW_qDEgBNi",
    "items_human_ins.json": "14Kb5SPBk_jfdLZ_CDBNitW98QLDlKR5O",
}


def stage_file(path):
    if path.is_file() and path.stat().st_size:
        return
    import gdown

    pending = path.with_suffix(".part")
    data_dir = os.environ.get("WEBSHOP_DATA_DIR")
    if data_dir:
        shutil.copyfile(Path(data_dir).expanduser() / path.name, pending)
    elif not gdown.download(id=FILES[path.name], output=str(pending), resume=True):
        raise RuntimeError(f"Download failed for {path.name}; point WEBSHOP_DATA_DIR at cached WebShop data")
    with pending.open("rb") as stream:
        if stream.read(1) not in (b"{", b"["):
            raise ValueError(f"Expected JSON in {pending}")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("profile", choices=("small", "full"))
    args = parser.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    file_path, attr_path = data_paths(source, args.profile)
    files = (file_path, attr_path, source / "data/items_human_ins.json")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    for file in files:
        stage_file(file)
    hashes = "\n".join(f"{file.name} {sha256_file(file)}" for file in files)
    fingerprint = hashlib.sha256(((source / ".upstream-revision").read_text() + hashes).encode()).hexdigest()
    marker = source / f"data-{args.profile}.sha256"
    index = index_path(source, args.profile)
    if index.is_dir() and any(index.glob("segments_*")) and marker.is_file() and marker.read_text().strip() == fingerprint:
        print(f"Verified existing index {index}")
        return
    if index.exists():
        raise ValueError(f"Existing index has different data: {index}. Use a fresh WEBSHOP_ROOT.")

    from web_agent_site.engine.engine import load_products

    small = args.profile == "small"
    products, *_ = load_products(str(file_path), str(attr_path), num_products=1000 if small else None, human_goals=not small)
    if not products:
        raise ValueError("WebShop catalog is empty")
    index.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=index.parent) as tmp:
        staging = Path(tmp)
        docs = staging / "docs"
        docs.mkdir()
        with (docs / "documents.jsonl").open("w") as stream:
            for product in products:
                options = ", and ".join(
                    f"{name}: {', '.join(values)}" for name, values in product["options"].items()
                )
                text = " ".join((product["Title"], product["Description"], product["BulletPoints"][0], options))
                stream.write(json.dumps({"id": product["asin"], "contents": text.lower(), "product": product}) + "\n")
        pending = staging / "index"
        subprocess.run([
            sys.executable, "-m", "pyserini.index.lucene",
            "--collection", "JsonCollection", "--input", str(docs), "--index", str(pending),
            "--generator", "DefaultLuceneDocumentGenerator", "--threads", "1",
            "--storePositions", "--storeDocvectors", "--storeRaw",
        ], check=True)
        if not any(pending.glob("segments_*")):
            raise RuntimeError("Lucene did not write an index")
        (staging / "fingerprint").write_text(fingerprint + "\n")
        (staging / "fingerprint").replace(marker)
        pending.rename(index)
    print(f"Prepared {len(products)} products and index {index}")


if __name__ == "__main__":
    main()
