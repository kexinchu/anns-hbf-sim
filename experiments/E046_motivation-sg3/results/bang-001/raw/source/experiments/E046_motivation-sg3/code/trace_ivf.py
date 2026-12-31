"""E046 T165. Reconstruct authenticated B4 traces; no simulation or GPU timing."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "build/tier-frontier"
SCALE = ROOT / "build/laion-ivf/scale/data"
TIER = ROOT / "experiments/laion-ivf-rabitq/tier-frontier"
EVID = TIER / "figure/recall-qps.csv"


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def file_sha(f):
    with f.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def check_truth():
    q = np.load(ROOT / "build/laion-ivf/graph-v1/query.npy")[:1024]
    gt = np.load(SCALE / "30m.gt.npy")[256:1280, :10]
    manifest = json.loads((TIER / "figure/manifest.json").read_text())
    assert digest(q) == manifest["query"]["sha256"]
    assert digest(gt) == manifest["exact_top10_30m"]["sha256"]
    return q, gt


def hits(ans, gt):
    assert ans.shape == gt.shape
    assert np.all(np.diff(np.sort(ans, axis=1), axis=1) > 0)
    return (ans[:, :, None] == gt[:, None, :]).any(axis=1).sum(axis=1)


def reference(method, p):
    prefix = {"ivf": "IVF–RaBitQ / fixed 256", "fusion": "FusionANNS stopping",
              "rummy": "RUMMY-style"}[method]
    with EVID.open(newline="") as f:
        row, = [r for r in csv.DictReader(f) if r["size_m"] == "30" and
                r["method"].startswith(prefix) and r["setting"] == f"nprobe={p}"]
    return row


def emit(folder, name, method, p, recall, pages, cuts, batch, base_us, overlap_us,
         useful_bytes, source, **extra):
    cuts = np.asarray(cuts, "i8")
    batch = np.asarray(batch, "i4")
    assert cuts[0] == 0 and cuts[-1] == len(pages) and np.all(np.diff(cuts) > 0)
    assert len(batch) + 1 == len(cuts) and len(overlap_us) == len(batch)
    assert np.array_equal(np.unique(batch), np.arange(256))
    assert len(useful_bytes) == len(base_us) == 256
    assert np.all(base_us > 0) and np.all(overlap_us >= 0)
    assert 0 <= pages.min() <= pages.max() < 11_250_000
    assert abs(recall - float(reference(method, p)["recall_at_10"])) < 1e-10
    final = folder / f"{name}.npz"
    if final.exists():
        raise FileExistsError(final)
    tmp = folder / f".{name}.part"
    with tmp.open("xb") as f:
        np.savez(f, method=method, config=f"nprobe={p}", recall=recall,
                 pages=pages.astype("u4", copy=False), cuts=cuts, batch=batch,
                 base_us=np.asarray(base_us, "f8"), overlap_us=np.asarray(overlap_us, "f8"),
                 useful_bytes=np.asarray(useful_bytes, "f8"),
                 source=str(source.relative_to(ROOT)), source_sha256=file_sha(source), **extra)
    tmp.rename(final)
    print(name, "recall", recall, "rounds", len(batch), "pages", len(pages), flush=True)


def old_group_ticks(ids):
    # Rerun the old sense_time(page_ids) as a fingerprint only. No old waits
    # become part of the reconstructed application or the new SG3 clock.
    occ = np.bincount(ids % 20000, minlength=20000).reshape(-1, 16)
    ready = np.zeros(16, "i8")
    for level in range(1, int(occ.max()) + 1):
        count = (occ >= level).sum(axis=0)
        ready = np.where(count, np.maximum(ready, level * 60000) + count * 64, ready)
    return ready.max()


def recover_selection(dist, ordered, p, pages, row):
    def valid(choice):
        ids = np.unique(choice)
        return (len(ids) == row[9] and pages[ids].sum() == row[4] and
                pages[choice].sum() == row[5])
    selection = ordered[:, :p].copy()
    if valid(selection):
        return selection, None
    # CPU/GPU FP32 at a tied nprobe boundary. Accept only a unique exchange
    # consistent with both archived page counts and the archived list count.
    matches = []
    for i in range(4):
        old, new = ordered[i, p-1:p+1]
        gap = float(dist[i, new] - dist[i, old])
        if gap > 1e-6:
            continue
        trial = selection.copy()
        trial[i, -1] = new
        if valid(trial):
            matches.append((trial, [int(row[0]), i, int(old), int(new), gap]))
    if len(matches) != 1:
        raise ValueError(f"Unresolved routing boundary p={p}, batch={row[0]}, n={len(matches)}")
    return matches[0]


def rummy(folder, q, gt):
    path = RAW / "rummy/30m.index.npz"
    with np.load(path) as f:
        sizes, rot, labels = (f[x] for x in ("sizes", "rotation", "labels"))
    pagelen = (sizes + 3) // 4
    start = np.r_[0, np.cumsum(pagelen[:-1])]
    reverse = np.empty(30_000_001, dtype="i4")
    reverse[labels] = np.arange(labels.size, dtype="i4")
    truth_lists = np.searchsorted(4 * start, reverse[gt], side="right") - 1
    del reverse, labels
    c_path = SCALE / "30m.centers.npy"
    centers = np.load(c_path)
    d = np.sum(centers * centers, axis=1) - 2 * ((q @ rot) @ centers.T)
    order = np.argsort(d, axis=1)[:, :481].astype("i4")
    info = dict(index_sha256=file_sha(path), centers_sha256=file_sha(c_path))
    for p in (80, 160, 320, 480):
        run = RAW / f"rummy/30m.p{p}.n1024.npz"
        arch = np.load(run)
        tab = arch["batches"]
        pre, post = arch["pre_ms"] * 1000, arch["post_ms"] * 1000
        comp, offsets = arch["compute_ms"] * 1000, arch["group_offsets"]
        old_ms = arch["io_ms"]
        old_ticks = np.rint(old_ms * 3e6).astype("i8")
        old_hits = hits(arch["answers"], gt)
        assert np.array_equal(old_hits.reshape(-1, 4).sum(axis=1), tab[:, 6])
        assert np.all(tab[:, 8] == np.diff(offsets))
        assert np.all(np.arange(256) == tab[:, 0])
        pages = np.empty(int(tab[:, 4].sum()), "u4")
        cuts = [0]
        batch = np.repeat(np.arange(256), np.diff(offsets))
        base = pre + post + comp[offsets[1:] - 1]
        overlap = np.roll(comp, 1)
        overlap[offsets[:-1]] = 0
        useful, changes, selected = [], [], []
        for b, row in enumerate(tab):
            sl = slice(4 * b, 4 * b + 4)
            probed, correction = recover_selection(d[sl], order[sl], p, pagelen, row)
            if correction is not None:
                changes.append(correction)
            selected.append(probed)
            eligible = (probed[:, :, None] == truth_lists[sl, None, :]).any(axis=1).sum()
            assert eligible == row[7]
            ids = np.unique(probed)
            useful.append(int(sizes[ids].sum()) * 1024)
            ends = np.r_[0, np.cumsum(pagelen[ids])]
            lo = 0
            a, z = offsets[b:b+2]
            assert a == len(cuts) - 1
            while lo < len(ids):
                hi = int(np.searchsorted(ends, ends[lo] + 8192, side="right") - 1)
                assert hi > lo
                begin = cur = cuts[-1]
                for idx in ids[lo:hi]:
                    n = int(pagelen[idx])
                    pages[cur:cur+n] = np.arange(start[idx], start[idx] + n, dtype="u4")
                    cur += n
                j = len(cuts) - 1
                assert old_group_ticks(pages[begin:cur]) == old_ticks[j], (p, b, j)
                cuts.append(cur)
                lo = hi
            assert z == len(cuts) - 1
            # In a serial stream of reads with two slots, each group after
            # the first overlaps the preceding group's GPU computation.
            service = base[b] + np.maximum(old_ms[a:z]*1000, overlap[a:z]).sum()
            assert abs(service - 1000 * row[3]) < 1e-6
        assert len(pages) == 1024 * float(reference("rummy", p)["pages_per_query"])
        emit(folder, f"rummy_p{p}", "rummy", p, old_hits.mean()/10, pages,
             cuts, batch, base, overlap, useful, run, pre_us=pre, post_us=post,
             compute_us=comp, group_offsets=offsets, selected_lists=np.vstack(selected),
             boundary_changes=json.dumps(changes), **info)
        del pages


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    queries, truth = check_truth()
    rummy(out, queries, truth)
