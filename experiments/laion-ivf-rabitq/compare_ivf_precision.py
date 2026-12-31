"""Measure only IVF-RaBitQ candidate generation on the fixed LAION index."""
import argparse
import csv
import fcntl
from pathlib import Path

import numpy as np

from graph_hbf_ab import Endpoint, Media
from ivf_bitwidth import measure
from run import DIM


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--variant", nargs=2, action="append", required=True,
                   metavar=("NAME", "LIBRARY"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    q = np.load(a.previous / "query.npy")
    gt = np.load(a.previous / "truth.npy")
    assert len(q) == len(gt) == 4096
    warm = np.load(a.root / "data/query.npy")[:128]
    dummy = Media(None, a.out)
    rows = []
    with (a.root / "hbf-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for batch in (1, 128, 256):
            reference = None
            for name, lib in a.variant:
                ep = Endpoint(a.root, a.out, "ivf", batch, 40, 0, Path(lib))
                try:
                    ep.batch(np.resize(warm, (batch, DIM)), dummy, True)
                    ids, times = measure(ep, dummy, q, gt, 1 if batch == 1 else 3)
                finally:
                    ep.close()
                if reference is None:
                    reference = ids
                intersection = sum(np.intersect1d(a, b, assume_unique=True).size
                                   for a, b in zip(ids, reference))
                row = dict(variant=name, batch=batch, queries=len(q), probes=40, top=256,
                           candidate_overlap=intersection / ids.size, **times)
                rows.append(row)
                print(row, flush=True)
    with (a.out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
