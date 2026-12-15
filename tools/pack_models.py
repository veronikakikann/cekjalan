"""Pack the five ONNX files for lossless delivery to browsers."""

import argparse
import gzip
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, help="Folder containing the five original ONNX files")
    parser.add_argument("destination", type=Path, help="Folder for the compressed browser assets")
    args = parser.parse_args()

    base_name = "dinov2-s-fold0.onnx"
    base = (args.models / base_name).read_bytes()
    base_bytes = np.frombuffer(base, dtype=np.uint8)
    args.destination.mkdir(parents=True, exist_ok=True)
    files = [(base_name + ".gz", base)]
    for fold in range(1, 5):
        original = (args.models / f"dinov2-s-fold{fold}.onnx").read_bytes()
        original_bytes = np.frombuffer(original, dtype=np.uint8)
        if len(original_bytes) != len(base_bytes):
            raise ValueError(f"Fold {fold} has a different file length from fold 0.")
        delta = original_bytes - base_bytes
        if (base_bytes + delta).tobytes() != original:
            raise ValueError(f"Could not reconstruct fold {fold}.")
        files.append((f"dinov2-s-fold{fold}.delta.gz", delta.tobytes()))

    total = 0
    for name, data in files:
        packed = gzip.compress(data, compresslevel=6, mtime=0)
        (args.destination / name).write_bytes(packed)
        total += len(packed)
        print(f"{name}: {len(packed) / 1_000_000:.2f} MB")
    print(f"Total: {total / 1_000_000:.2f} MB")


if __name__ == "__main__":
    main()
