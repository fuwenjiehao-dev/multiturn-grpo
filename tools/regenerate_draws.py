"""Recreate the frozen bootstrap weights. Optional dependency: numpy==2.3.5."""

import argparse
import csv
import gzip
import io
from pathlib import Path

import numpy as np

SEED = 20261203
REPLICATES = 5_000
ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "bootstrap.csv.gz"


def generate() -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["scenarios", "draw", "multiplicities"])
    for n in (39, 58, 60):
        # The original analysis restarted the same RNG for each sample size.
        rng = np.random.default_rng(SEED)
        draws = rng.multinomial(n, np.full(n, 1 / n), size=REPLICATES)
        for i, counts in enumerate(draws.tolist(), 1):
            writer.writerow([n, i, " ".join(map(str, counts))])
    return buffer.getvalue().encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new .csv.gz file instead of comparing.")
    args = parser.parse_args()
    content = generate()
    if args.output is not None:
        with args.output.open("xb") as f:
            with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as stream:
                stream.write(content)
        print(f"Wrote {args.output}")
    elif gzip.decompress(ARCHIVE.read_bytes()) != content:
        raise SystemExit("Stored bootstrap draws differ from the regenerated table.")
    else:
        print(f"All {3 * REPLICATES:,} bootstrap weight vectors match (NumPy {np.__version__}).")


if __name__ == "__main__":
    main()
