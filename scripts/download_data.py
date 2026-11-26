"""Download and verify the official Criteo Uplift v2.1 dataset."""

from __future__ import annotations

import gzip
import os
import ssl
import urllib.request
from pathlib import Path

import certifi


SOURCE_URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
    "criteo-research-uplift-v2.1.csv.gz"
)
EXPECTED_COLUMNS = [
    *(f"f{i}" for i in range(12)),
    "treatment",
    "conversion",
    "visit",
    "exposure",
]
EXPECTED_ROWS = 13_979_592
EXPECTED_BYTE_SIZE = 311_422_618
RAW_PATH = Path("data/raw/criteo-uplift-v2.1.csv.gz")


def download() -> int:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    partial_path = RAW_PATH.with_suffix(RAW_PATH.suffix + ".part")
    byte_size = 0
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(SOURCE_URL, timeout=60, context=context) as response:
        with partial_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                byte_size += len(chunk)

    if byte_size != EXPECTED_BYTE_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_BYTE_SIZE:,} bytes, downloaded {byte_size:,} bytes"
        )

    os.replace(partial_path, RAW_PATH)
    return byte_size


def inspect_gzip() -> tuple[list[str], int]:
    with gzip.open(RAW_PATH, "rt", encoding="utf-8", newline="") as stream:
        header = stream.readline().rstrip("\r\n").split(",")
        data_rows = sum(1 for _ in stream)

    if header != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns: {header}")
    if data_rows != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} rows, found {data_rows:,}")
    return header, data_rows


def main() -> None:
    byte_size = download()
    columns, data_rows = inspect_gzip()
    print(f"Saved {RAW_PATH} ({byte_size:,} bytes)")
    print(f"Rows: {data_rows:,}; columns: {len(columns)}")
    print(f"Source: {SOURCE_URL}")


if __name__ == "__main__":
    main()
