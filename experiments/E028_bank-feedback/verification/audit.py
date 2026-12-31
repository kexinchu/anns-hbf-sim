"""T091. Independent CPU audit, with no imports from experiment code.

Use an external flock as in handoff-review.md. A run argument enables
exhaustive checks of the GPU archive in addition to the FP64 samples.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[1]
SP = ROOT / "build/tier30/spann"
DB = ROOT / "build/laion-ivf/scale/data"
P = (64, 256, 384, 512, 640, 768, 960)
BATCHES = (0, 7, 14, 15, 16, 23, 30, 31)
N = 30_000_000


def exp(number):
    return next(E.parent.glob(f"E{number:03d}_*"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_raw(path):
    meta = json.loads((path.parents[1] / "run.json").read_text())
    assert meta["status"] == "completed" and meta["exit_code"] == 0
    assert sha(path) == meta["raw_sha256"][str(path.relative_to(ROOT))], path
    return path


def build_positions(ids, offsets, reference):
    # Append each list number to its vector's key, most significant field first.
    # Entries not assigned to a third list retain that field's all-ones sentinel.
    signature = np.full(N, 2**51 - 1, dtype="u8")
    depth = np.zeros(N, "u1")
    for h, (start, end) in enumerate(zip(offsets, offsets[1:])):
        records = ids[start:end]
        delta = np.uint64(131071 ^ h) << (34 - 17 * depth[records]).astype("u8")
        signature[records] ^= delta
        depth[records] += 1
    assert depth.max() == 3
    placement = np.empty(N, "i4")
    placement[np.argsort(signature, kind="stable")] = np.arange(N, dtype="i4")
    assert hashlib.sha256(placement).hexdigest() == reference["tuple-slot"]
    return placement


def reference():
    raw = exp(25) / "results/gpu-001/raw"
    trace = np.load(check_raw(raw / "trace.npz"))
    cuts = trace["cuts"]
    assert len(cuts) == 33 and cuts[-1] == 31_143_678
    pg = np.memmap(check_raw(raw / "old.pages.i32"), "<i4", "r")
    mask = np.memmap(check_raw(raw / "masks.u8"), "u1", "r").reshape(6, -1)[0]
    refs = np.memmap(check_raw(raw / "refs.u16"), "<u2", "r").reshape(6, -1)[0]
    assert len(pg) == len(mask) == len(refs) == cuts[-1]
    assert mask.min() > 0 and mask.max() <= 15 and refs.sum() == 80_870_579
    assert sum(i.bit_count() * int(n) for i, n in enumerate(np.bincount(mask))) == 68_008_274
    oracle = np.load(exp(23) / "verification/oracle.npz")
    keys = np.stack([oracle[k].reshape(32, 64, 10) for k in ("seed", "first", "final")], axis=1)
    np.testing.assert_array_equal(trace["keys"][:, 0], keys)
    truth = np.load(DB / "30m.gt.npy")[256:1280]
    answer = keys[:, 2].astype("i4").reshape(2, 1024, 10)
    hits = (answer[:, :, :, None] == truth[None, :, None, :]).any(3).sum((1, 2))
    assert hits.tolist() == [9735, 9735]
    print("PASS E025 vs E023 ordered keys", keys.shape, "GT hits", hits, flush=True)
    return cuts, pg, mask, refs, keys


def sample_bounds(x, q, threshold):
    # Condition on the sign, then find the endpoints of the bin in absolute
    # magnitude. Reversing the query for sign-bit-one avoids swapping endpoints.
    assert x.dtype == np.dtype("<f2") and np.isfinite(x).all()
    q = q.astype("f8")
    squared = ((q - x.astype("f8")) ** 2).sum(1)
    folded = np.where(np.signbit(x), -q, q)
    magnitude = np.abs(x).view("<u2")
    limit = threshold.astype("f8") * 1.0001 + 1e-7
    previous = np.zeros(len(x))
    for size in P:
        width = 1 << (16 - size // 64)
        first = magnitude // width * width
        last = np.minimum(first + (width - 1), 0x7bff)
        lo, hi = first.view("<f2").astype("f8"), last.view("<f2").astype("f8")
        bound = ((folded - np.clip(folded, lo, hi)) ** 2).sum(1)
        assert (bound >= previous).all() and (bound <= squared).all()
        previous = bound
        yield size, bound <= limit, np.abs(bound - limit).min()


def sample(data, gpu):
    cuts, pg, mask, refs, keys = data
    reference_hash = json.loads((exp(4) / "results/layout-001/raw/input-sha256.json").read_text())
    for path in (SP / "directory.npz", SP / "posting_ids.i32", SP / "staged/p35.npz", DB / "30m.gt.npy"):
        assert sha(path) == reference_hash[str(path.relative_to(ROOT))]
    postings = np.memmap(SP / "posting_ids.i32", "<i4", "r")
    off = np.load(SP / "directory.npz")["record_offsets"]
    pos = build_positions(postings, off, reference_hash)
    staged = np.load(SP / "staged/p35.npz")
    np.testing.assert_array_equal(staged["answers"], keys[:, 2].astype("i4").reshape(2048, 10))
    q = np.load(ROOT / "build/laion-ivf/graph-v1/query.npy")[:1024]
    tau = (keys[:, 0, :, -1] >> 32).astype("<u4").view("<f4")
    assert np.flatnonzero(tau == 0).tolist() == [471, 952, 1495, 1976]
    heads, active = staged["selected_heads"], staged["active"]
    take = np.full(N // 4, -1, "i4")
    rng = np.random.default_rng(28091)
    count = np.zeros((len(P), 3), "i8")
    margin = np.full(len(P), np.inf)
    with (DB / "30m.f16").open("rb") as file:
        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
        for b in BATCHES:
            sl = slice(b * 64, (b + 1) * 64)
            pages = pg[cuts[b]:cuts[b + 1]]
            assert (np.diff(pages) > 0).all()
            # Include random pages, both segment boundaries, two top winners
            # per query, and extra pages of the two zero-distance queries.
            winners = pos[keys[b, 2, :, :2].astype("i4").ravel()] // 4
            extra = [pos[postings[off[h]:off[h + 1]:64]] // 4
                     for h in heads[sl][active[sl] & (tau[b, :, None] == 0)]]
            selected = np.unique(np.r_[pages[[0, 524287, 524288, -1]],
                                       rng.choice(pages, 96, replace=False),
                                       np.concatenate([winners] + extra)])
            selected = selected[np.isin(selected, pages, kind="sort")]
            addr = cuts[b] + np.searchsorted(pages, selected)
            take[selected] = np.arange(len(selected))
            records = np.concatenate([postings[off[h]:off[h + 1]] for h in heads[sl][active[sl]]])
            owner = np.repeat(np.arange(64), (np.diff(off)[heads[sl]] * active[sl]).sum(1))
            slots = pos[records]
            local = take[slots // 4]
            keep = local >= 0
            take[selected] = -1
            ix, row, who = local[keep], (1 << (slots[keep] % 4)).astype("u1"), owner[keep]
            exact = np.zeros(len(selected), "u1")
            np.bitwise_or.at(exact, ix, row)
            np.testing.assert_array_equal(mask[addr], exact)
            np.testing.assert_array_equal(refs[addr], np.bincount(ix, minlength=len(selected)))
            ids, inv = np.unique(records[keep], return_inverse=True)
            raw = b"".join(os.pread(file.fileno(), 1024, int(v) * 1024) for v in ids)
            x = np.frombuffer(raw, "<f2").reshape(len(ids), 512)[inv]
            results = sample_bounds(x, q[(64 * b + who) % 1024], tau[b, who])
            for j, (size, live, gap) in enumerate(results):
                m = np.zeros(len(selected), "u1")
                np.bitwise_or.at(m, ix[live], row[live])
                r = np.bincount(ix[live], minlength=len(selected))
                count[j] += len(selected), len(ix), live.sum()
                margin[j] = min(margin[j], gap)
                if gpu:
                    np.testing.assert_array_equal(gpu[size][0][addr], m)
                    np.testing.assert_array_equal(gpu[size][1][addr], r)
    print("PASS E004 position hash, E025 original masks/refs and FP64 bounds",
          "vs GPU" if gpu else "without GPU output")
    print("P, sampled pages, references, survivors, nearest guard gap")
    for size, values, gap in zip(P, count, margin):
        print(size, *values, f"{gap:.8g}")


def check_gpu(data, run):
    cuts, pg, mask, refs, keys = data
    raw = E / "results" / run / "raw"
    np.testing.assert_array_equal(np.load(check_raw(raw / "cuts.npy")), cuts)
    output = np.load(check_raw(raw / "keys.npy"))
    assert output.shape == (32, 8, 3, 64, 10) and output.dtype == np.dtype("<u8")
    np.testing.assert_array_equal(output, np.broadcast_to(keys[:, None], output.shape))
    print("PASS GPU ordered seed/segment/final keys", output.size)
    gpu = {}
    for size in P:
        m = np.memmap(check_raw(raw / f"p{size}.u8"), "u1", "r")
        r = np.memmap(check_raw(raw / f"r{size}.u16"), "<u2", "r")
        assert len(m) == len(r) == len(pg)
        assert not (m & ~mask).any() and (r <= refs).all() and ((r == 0) == (m == 0)).all()
        assert (np.array([i.bit_count() for i in range(16)], "u1")[m] <= r).all()
        gpu[size] = m, r
        mask, refs = m, r
        print("PASS GPU monotone masks/refs", size, np.count_nonzero(m), int(r.sum()))
    return gpu


if __name__ == "__main__":
    assert tuple(json.loads((E / "configs/grid.json").read_text())["P"]) == P
    inputs = reference()
    sample(inputs, check_gpu(inputs, sys.argv[1]) if len(sys.argv) > 1 else None)
