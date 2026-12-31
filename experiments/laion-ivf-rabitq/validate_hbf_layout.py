"""Replay sampled layout traces in full EventLab and its reduced model."""
import argparse
import json
from pathlib import Path

import numpy as np

from graph_hbf_ab import Media, media_model


def groups(path, indices):
    with np.load(path) as data:
        pages = data["pages"].astype("i8")
        offsets = data["offsets"]
    return [pages[offsets[i]:offsets[i + 1]] for i in indices]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("server", type=Path)
    p.add_argument("layout", choices=("id", "ivf-cluster"))
    a = p.parse_args()
    cases = [(1, i, pages) for i, pages in enumerate(
        groups(a.out / f"b1-{a.layout}-trace.npz", range(4)))]
    cases.append((4096, 53, groups(a.out / f"b4096-{a.layout}-trace.npz", [53])[0]))
    image = a.out / f"validation-{a.layout}-pages.txt"
    pages = np.unique(np.concatenate([pages for _, _, pages in cases]))
    image.write_text("".join(f"{page}\n" for page in pages))
    reduced = Media(None, a.out, fast=media_model(a.model))
    full = Media(a.server, a.out, image=image)
    records = []
    try:
        for batch, group, pages in cases:
            reduced.begin()
            full.begin()
            reduced_ps = reduced.fetch(pages)
            full_ps = full.fetch(pages)
            row = dict(batch=batch, group=group, pages=len(pages), full_ps=full_ps,
                       reduced_ps=reduced_ps, signed_error=reduced_ps / full_ps - 1,
                       full_senses=full.senses, reduced_senses=reduced.senses)
            print(json.dumps(row), flush=True)
            records.append(row)
    finally:
        full.close()
    (a.out / f"validation-{a.layout}.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
