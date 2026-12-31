"""Compare chunked upstream SPANN replica assignment to an archived official 1M build."""

import json
import subprocess
import numpy as np
from spann30_build import compile_tool
from spann30_head import DATA, OUT
from spann_index import ROOT, RECORD, PAGE


def compare():
    n = 32768
    directory = np.load(ROOT / "directory.npz")
    work = OUT / "validation"
    work.mkdir(exist_ok=True)
    directory["heads"].tofile(work / "head.i32")
    tool = compile_tool("assign")
    subprocess.run(
        [
            str(tool),
            str(ROOT / "index/HeadIndex"),
            str(DATA / "30m.f16"),
            str(work / "head.i32"),
            str(work),
            "2",
            str(n),
        ],
        check=True,
    )
    image = np.memmap(ROOT / "posting.f16.img", "u1", "r")
    ids = []
    max_counts = directory["counts"].max()
    capped = set()
    for h, (page, count) in enumerate(zip(directory["offsets"], directory["counts"])):
        rows = np.frombuffer(image, RECORD, int(count), int(page) * PAGE)["id"]
        keep = rows[rows < n]
        ids.extend((h, int(v)) for v in keep)
        if count == max_counts:
            capped.add(h)
    native = set(ids)
    edges = np.fromfile(
        work / "edge0.bin", dtype=[("h", "<i4"), ("dist", "<f4"), ("v", "<i4")]
    )
    ours = set(zip(edges["h"], edges["v"]))
    missing = native - ours
    extra = ours - native
    mismatches = [(int(h), int(v)) for h, v in extra if h not in capped]
    report = dict(
        n=n,
        upstream_archived=len(native),
        upstream_chunked=len(ours),
        missing=len(missing),
        extra_after_cut=len(extra),
        extra_on_uncapped=len(mismatches),
        sample_missing=[(int(h), int(v)) for h, v in sorted(missing)[:8]],
        sample_unexpected=mismatches[:8],
    )
    print(report)
    (work / "check.json").write_text(json.dumps(report, indent=2) + "\n")
    if missing or mismatches:
        raise RuntimeError("unexpected difference from original SPTAG postings")


if __name__ == "__main__":
    compare()
