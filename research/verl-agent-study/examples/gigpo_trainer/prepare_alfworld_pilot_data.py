"""Prepare the small text-only parquet inputs without fetching an unrelated dataset."""

import argparse
import os
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def prepare(data_root):
    directory = data_root / "text"
    directory.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        path = directory / f"{split}.parquet"
        if not path.exists():
            table = pa.Table.from_pylist([
                {
                    "data_source": "text",
                    "prompt": [{"role": "user", "content": ""}],
                    "ability": "agent",
                    "extra_info": {"split": split, "index": index},
                }
                for index in range(16)
            ])
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".parquet") as temporary:
                pq.write_table(table, temporary.name)
                # Keep an existing file intact if another preparation process finished first.
                temporary_path = Path(temporary.name)
                try:
                    os.link(temporary_path, path)
                except FileExistsError:
                    pass
        metadata = pq.read_metadata(path)
        columns = set(metadata.schema.to_arrow_schema().names)
        expected = {"data_source", "prompt", "ability", "extra_info"}
        if metadata.num_rows != 16 or not expected.issubset(columns):
            raise ValueError(f"{path} needs 16 text slots and columns {sorted(expected)}. Use a new DATA_ROOT.")
        print(f"{path}: verified {metadata.num_rows} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    prepare(parser.parse_args().data_root)


if __name__ == "__main__":
    main()
