"""Write the placeholder text batches consumed by the environment trainer."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("train", type=int)
    parser.add_argument("validation", type=int)
    args = parser.parse_args()

    import pyarrow as pa
    from pyarrow.parquet import write_table

    args.directory.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", args.train), ("test", args.validation)):
        rows = [
            {
                "data_source": "text",
                "prompt": [{"role": "user", "content": ""}],
                "ability": "agent",
                "extra_info": {"split": split, "index": index},
            }
            for index in range(count)
        ]
        write_table(pa.Table.from_pylist(rows), args.directory / f"{split}.parquet")


if __name__ == "__main__":
    main()
