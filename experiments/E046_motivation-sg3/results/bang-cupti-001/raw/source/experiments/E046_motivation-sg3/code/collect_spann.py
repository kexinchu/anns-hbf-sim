"""E046/T166 re-collection. Follow E028 gap_collect.py at 855c727, SPANN arm."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from trace_spann import BASE, ROOT, GT, Q, extract, digest, sha256

POSTINGS = [15, 19, 20, 27, 35, 68]
FIXTURE = [16, 24, 28, 35, 96]


def collect(raw):
    sys.path.insert(0, str(BASE.resolve()))
    import spann30_staged as staged
    from spann30_check import validate
    import cupy, cuvs
    print("versions", cupy.__version__, cuvs.__version__, np.__version__, flush=True)
    assert not (raw / "frontier.csv").exists() and not list(raw.glob("p*.npz"))
    known = staged.known_demands
    def fixture(root, requested):
        assert list(requested) == POSTINGS
        return known(root, FIXTURE)
    staged.known_demands = fixture
    staged.bench(ROOT, raw, POSTINGS, 2, 8)
    validate(ROOT, str(raw))


def export(src, dest):
    q = np.load(Q, mmap_mode="r")[:1024]
    gt = np.load(GT, mmap_mode="r")[256:1280]
    qsha, gsha = [sha256(a.tobytes()).hexdigest() for a in (q, gt)]
    assert qsha == "cbd05e552a87abbca24c724a1acb84d5595d83b5c4afca688c648d967779f05b"
    assert gsha == "e5892f7430bd2faeb52c1b38b36b6899739d012e6964efd9117001b354c0ca16"
    with np.load(ROOT / "directory.npz") as d:
        pages, records = d["offsets"], d["record_offsets"]
    ids = np.memmap(ROOT / "posting_ids.i32", "<i4", "r")
    sources = {str(x): digest(x) for x in (ROOT / "directory.npz", ROOT / "posting_ids.i32",
               src / "frontier.csv", BASE / "spann30_query.py", BASE / "spann30_staged.py",
               BASE / "spann30_query.cu", BASE / "spann30_media.cpp", BASE / "spann30_check.py")}
    sources.update(query_1024_c_order=qsha, gt_256_to_1279_c_order=gsha)
    with (src / "frontier.csv").open() as f:
        rows = {int(r["setting"].split("=")[1]): r for r in csv.DictReader(f)}
    assert set(rows) == set(POSTINGS)
    dest.mkdir(parents=True, exist_ok=True)
    totals = []
    for p in POSTINGS:
        path = src / f"p{p}.npz"
        row = rows[p]
        assert int(row["repeat"]) == 2 and float(row["peak_gib"]) <= 7
        hits = n = fee = 0
        for trace in extract(p, path, gt, pages, records, ids, {**sources, str(path):digest(path)}):
            hits += trace["recall"]
            n += len(trace["pages"])
            fee += trace["base_us"].sum()
            # E028 pooled a fresh pair of lists=35 runs with two prior staged passes.
            trace["repeat"] += 2 if p == 35 else 0
            name = f"spann_p{p:03d}_r{trace['repeat']}.npz"
            with (dest / name).open("xb") as out:
                np.savez(out, **trace)
        np.testing.assert_allclose([hits/2, n/2048, fee/(512*1000)],
                                   [float(row[k]) for k in ("recall", "pages_q", "gpu_ms")],
                                   rtol=0, atol=1e-12)
        totals.append(dict(lists=p, pages=n, hits=round(hits*10240), recall=hits/2))
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--export-from", type=Path)
    args = parser.parse_args()
    out = args.raw.resolve()
    if args.export_from:
        export(args.export_from.resolve(), out / "traces")
    else:
        collect(out)
        export(out, out / "traces")
