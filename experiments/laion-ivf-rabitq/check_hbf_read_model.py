"""Replay sampled graph and rerank page groups in full and reduced EventLab."""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np

from graph_hbf_ab import Media


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    out = args.out
    samples = []
    for arm in ("graph-exact", "graph-rabitq", "ivf"):
        archive = np.load(out / f"{arm}-b4096-i24-p40-s0-n4096-pages.npz")
        for group, size in enumerate((1, 8, 64, 256, 1024)):
            samples.append((arm, archive[f"arr_{group}"][:size]))
        samples.append((arm, archive["arr_5"]))
    image = out / "validation-pages.txt"
    seed = np.unique(np.concatenate([pages for _, pages in samples]))
    image.write_text("".join(f"{page}\n" for page in seed))
    fast = ctypes.CDLL(str((out / "hbf_read.so").resolve()))
    fast.estimate.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
    fast.estimate.restype = ctypes.c_uint64
    fast.reset.argtypes = [ctypes.c_bool]
    fast.reset.restype = None
    fast.reset(True)
    detailed = Media(args.binary, out, image=image)
    reduced = Media(None, out, fast=fast)
    records = []
    try:
        for arm, pages in samples:
            detailed.begin()
            reduced.begin()
            elapsed = detailed.fetch(pages)
            estimate = reduced.fetch(pages)
            row = dict(arm=arm, pages=len(pages), detailed_ps=elapsed, reduced_ps=estimate,
                       relative_error=(estimate / elapsed - 1),
                       detailed_senses=detailed.senses, reduced_senses=reduced.senses)
            records.append(row)
            print(json.dumps(row), flush=True)
    finally:
        detailed.close()
    (out / "model-validation.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
