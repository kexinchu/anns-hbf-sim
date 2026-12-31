"""Audit pre-cut index membership for exact NN of calibration and evaluation queries."""

import subprocess
import numpy as np
from spann30_head import OUT, DATA
from spann30_build import compile_tool


def main():
    target = OUT / "validation/gt_assignment"
    target.mkdir(parents=True, exist_ok=True)
    truth = np.load(DATA / "30m.gt.npy")[:, :10]
    ids = np.unique(truth).astype("i4")
    h = np.load(OUT / "heads.npy")
    raw = np.memmap(DATA / "30m.f16", "<f2", "r", shape=(30_000_000, 512))
    raw[ids].tofile(target / "raw.f16")
    # Upstream expects a set of records to exclude as (already resident) heads.
    positions = np.searchsorted(ids, h)
    is_head = ids[np.minimum(positions, len(ids) - 1)] == h
    np.where(is_head, positions, len(ids) + np.arange(len(h))).astype("i4").tofile(
        target / "exclude.i32"
    )
    subprocess.run(
        [
            str(compile_tool("assign")),
            str(OUT / "index/HeadIndex"),
            str(target / "raw.f16"),
            str(target / "exclude.i32"),
            str(target),
            "2",
            str(len(ids)),
        ],
        check=True,
    )
    edges = np.fromfile(
        target / "edge0.bin", dtype=[("h", "<i4"), ("d", "<f4"), ("v", "<i4")]
    )
    heads = np.full((len(ids), 3), -1, "i4")
    counts = np.zeros(len(ids), "i4")
    for e in edges:
        heads[e["v"], counts[e["v"]]] = e["h"]
        counts[e["v"]] += 1
    heads[positions[is_head], 0] = np.flatnonzero(is_head)
    assert (heads[:, 0] >= 0).all()
    np.savez(
        OUT / "validation/gt_membership.npz",
        ids=ids,
        heads=heads,
        ids_that_are_heads=np.isin(ids, h),
    )
    print(
        len(ids),
        "unique GT IDs, including",
        is_head.sum(),
        "resident heads",
        flush=True,
    )


if __name__ == "__main__":
    main()
