#!/usr/bin/env python3
"""Writes the small pyarrow Parquet fixtures of the shared reader tests.

Run through scripts/make_parquet_fixtures.sh (creates a venv) or with any python that has
pyarrow. The fixtures cover: snappy + dictionary (pyarrow defaults), nested list-of-struct
columns with zstd and data page v2, and the gzip/brotli/lz4 codecs.
"""
import pathlib

import pyarrow as pa
import pyarrow.parquet as pq

OUT = pathlib.Path(__file__).resolve().parent.parent / "rust" / "engine" / "testdata" / "parquet"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t1 = pa.table({"question": ["2+2?", "3+3?"], "answer": ["4", "6"], "n": [1, 2]})
    pq.write_table(t1, OUT / "plain_snappy.parquet")
    msgs = [
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        [{"role": "user", "content": "bye"}],
    ]
    t2 = pa.table(
        {
            "messages": pa.array(
                msgs,
                type=pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())])),
            ),
            "chosen": ["good", "better"],
            "rejected": ["bad", "worse"],
        }
    )
    pq.write_table(t2, OUT / "nested_zstd.parquet", compression="zstd", data_page_version="2.0", use_dictionary=True)
    pq.write_table(t1, OUT / "gzip.parquet", compression="gzip")
    pq.write_table(t1, OUT / "brotli.parquet", compression="brotli")
    pq.write_table(t1, OUT / "lz4.parquet", compression="lz4")
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
