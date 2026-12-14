"""Convert the original, checksummed Toronto CIFAR-10 Python batches to binary."""

import argparse
import hashlib
import pickle
from pathlib import Path

import numpy as np

CHECKSUMS = [
    "c99cafc152244af753f735de768cd75f",
    "d4bba439e000b95fd0a9bffe97cbabec",
    "54ebc095f3ab1f0389bbae665268c751",
    "634d18415352ddfa80567beed471001a",
    "482c414d41f54cd18b22e5b47cb7c3cb",
    "40351d587109b95175f43aff81a1287e",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(exist_ok=True, parents=True)
    for index, checksum in enumerate(CHECKSUMS, 1):
        name = f"data_batch_{index}" if index < 6 else "test_batch"
        raw = (args.source / name).read_bytes()
        if hashlib.md5(raw).hexdigest() != checksum:
            raise ValueError(f"unexpected CIFAR-10 batch {name}")
        data = pickle.loads(raw, encoding="bytes")
        labels = np.array(data[b"labels"], dtype=np.uint8)
        batch = np.column_stack([labels, data[b"data"]])
        batch.tofile(args.destination / f"{name}.bin")


if __name__ == "__main__":
    main()
