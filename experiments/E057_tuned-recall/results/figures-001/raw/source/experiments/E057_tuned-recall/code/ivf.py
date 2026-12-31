"""T209 | L0 page streams for the E055 IVF and Fusion stopping-rule points."""
import csv
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

E47 = Path("experiments/E047_h200-comparison/results")
E50 = Path("experiments/E050_serial-sharing/results")
E55 = Path("experiments/E055_recall-h200/results/ivf-001/raw")
E57 = Path("experiments/E057_tuned-recall/results")
SHAPES = (4, 8, 16, 32, 64, 96, 112, 120, 128, 256)
PROBES = (160, 180, 220, 275, 320, 350, 420, 480, 600)
N, HOT, BASE = 1024, 6_500_000, 7_500_000
INPUTS = {}


@lru_cache(None)
def registry(run):
    m = json.loads((run / "run.json").read_text())
    assert m["status"] == "completed"
    return m["raw_sha256"]


def read(path):
    path = Path(path)
    key = str(path)
    if key not in INPUTS:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if "results" in path.parts:
            root = next(t for t in path.parents if (t / "run.json").exists())
            assert registry(root)[key] == digest
        INPUTS[key] = digest
    return path


def load(path):
    with np.load(read(path)) as values:
        return dict(values)


def table(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def short_calibration():
    costs = {}
    for run in ("ivf-trace-001", "ivf-edge-002"):
        with read(E47 / run / "raw/calibration.csv").open() as f:
            for r in csv.DictReader(f):
                if r["stage"] == "short":
                    costs[int(r["B"])] = float(r["target_us"]), float(r["host_us"])
    costs[256] = tuple(4*x for x in costs[64])
    return costs


def cold_addresses(ids):
    return np.unique(ids[ids >= HOT] // 8 + BASE).astype("u4")


def recover(p, d, uncertainty):
    # Cross-check fresh B4 scan owners against archived cold unions. If just
    # one owner fails, retain only the pages implied by that union and Top-256.
    if p == 350:
        h = np.load(read(E47 / "ivf-scan-002/raw/short.npy"))
        e50 = load(E50 / "ivf-trace-001/raw/traces/ivf_b1_L0.npz")
    else:
        h = load(E57 / "ivf-scan-001/raw" / f"short_p{p}.npz")["short"]
    assert h.shape == (N, 512) and h.min() >= 0 and h.max() < 30_000_000
    assert (np.diff(np.sort(h, axis=1), axis=1) > 0).all()
    final = d["candidates"]
    cold = [cold_addresses(row) for row in h]
    for k in range(N // 4):
        indices = range(4*k, 4*k+4)
        original = d["pages"][d["cuts"][2*k]:d["cuts"][2*k+1]]
        bad = [q for q in indices if not np.isin(cold[q], original).all()
               or not np.isin(final[q], h[q]).all()]
        if bad:
            assert len(bad) == 1
            q, = bad
            others = np.concatenate([cold[j] for j in indices if j != q])
            cold[q] = np.union1d(np.setdiff1d(original, others), cold_addresses(final[q]))
            upper = min(len(original), 512 - int((final[q] < HOT).sum()))
            assert len(cold[q]) <= upper
            uncertainty.append(dict(nprobe=p, query=q, known=len(cold[q]), upper=upper,
                                    max_extra=upper-len(cold[q])))
        assert np.array_equal(original, np.unique(np.concatenate(cold[4*k:4*k+4])))
    for q, row in enumerate(cold):
        assert np.isin(cold_addresses(final[q]), row).all()
        if p == 350:
            assert np.array_equal(row, e50["pages"][e50["cuts"][2*q]:e50["cuts"][2*q+1]])
    return cold


def vector_rounds(d, width, stop):
    # L0 de-duplicates within each query and remembers its own earlier rounds.
    result = []
    ids = d["candidates"][:, :stop] // 4
    for start in range(0, stop, width):
        seq = [np.setdiff1d(row[start:start+width], row[:start]).astype("u4") for row in ids]
        result.append(seq)
        # Reproduce E055's L1 stream independently as a check on round boundaries.
        for k, block in enumerate(ids.reshape(-1, 4, stop)):
            expected = np.setdiff1d(block[:, start:start+width], block[:, :start])
            j = k * (1+stop//width) + 1 + start//width
            assert np.array_equal(expected, d["pages"][d["cuts"][j]:d["cuts"][j+1]])
    for q, row in enumerate(ids):
        assert sum(len(s[q]) for s in result) == len(np.unique(row))
    return result


def chunks(n, p):
    if n == 256:
        return (64,)*4
    if p == 600 and n >= 112:
        return {112: (64,32,16), 120: (64,32,16,8), 128: (64,64)}[int(n)]
    return (int(n),)


def export(out, base, p, b, d, rounds, cal, ratios, b4_ratio, floor, growth):
    method = str(d["method"])
    point = f"{method}_p{p}"
    nr = len(rounds)
    stop = 256 if method == "ivf" else 96
    sizes = np.diff(np.r_[np.arange(0, N, b), N])
    nb = len(sizes)
    batch = np.repeat(np.arange(nb, dtype="i4"), nr)
    assert np.array_equal(base["batch"], batch)
    lengths, parts, useful = [], [], []
    for i in range(0, N, b):
        useful.append(np.unique(d["candidates"][i:i+b, :stop]).size * 1024)
        for seq in rounds:
            parts.extend(seq[i:i+b])
            lengths.append(sum(map(len, seq[i:i+b])))
    useful = np.asarray(useful, dtype="i8")
    pages = np.concatenate(parts)
    cuts = np.r_[0, np.cumsum(lengths, dtype="i8")]
    assert pages.dtype == np.uint32 and cuts[-1] == len(pages) and min(lengths) > 0
    n = np.asarray(lengths).reshape(nb, nr)
    landing = int(max(n[:, 0].max(), n[:, 1:].sum(1).max()))
    # Charge any observed incremental RMM pool growth above E050, with no
    # credit for less scratch. A serialized short scan reuses the same pool.
    reserved = max([0] + [growth[k,350] for x in sizes for k in chunks(x,350) if k >= 64])
    observed = max([0] + [growth[k,p] for x in sizes for k in chunks(x,p)
                          if k >= 64 and p >= 350])
    extra = max(0, observed - reserved)
    shared = int(base["shared_bytes"]) + extra
    private = int(base["private_bytes"]) + 4096 * (landing - int(base["landing_pages"]))
    peak = shared + private + 32 * max(lengths)
    assert private >= 4096 * landing
    invalid = int(peak > 7 * 2**30)

    # E050 prices are for these exact batch sizes, including the real tail.
    # Keep host work, planning, decode and scoring fixed. Only the GPU part
    # of the short scan changes with same-width short-scan measurements.
    pre, post = base["pre_us"].copy(), base["post_us"]
    planner = base["planner_us"]
    target = np.array([cal[int(x)][0] for x in sizes])
    np.testing.assert_allclose((pre - planner)[::nr], target, atol=1e-8, rtol=0)
    assert (pre.reshape(nb, nr)[:, 1:] == planner.reshape(nb, nr)[:, 1:]).all()
    def charge(x, substitute=None):
        assert sum(chunks(x,p)) == x
        total = 0.
        for k in chunks(x,p):
            price, h = cal[k]
            gpu = (price - h) * (ratios[k,p] if substitute is None else substitute)
            assert gpu >= floor*k
            total += h + gpu
        return total
    projected = np.asarray([charge(x) for x in sizes])
    legacy = pre.copy()
    legacy[::nr] += np.asarray([charge(x, b4_ratio) for x in sizes]) - target
    linear = np.asarray([charge(x, p/350) for x in sizes])
    if p != 350:
        pre[::nr] += projected - target
    app = pre.sum() + post.sum()
    if p == 350:
        for k, value in dict(pages=pages, cuts=cuts, batch=batch, useful_bytes=useful,
                             answers=d["answers"], hits=d["hits"], pre_us=pre, post_us=post,
                             shared_bytes=shared, private_bytes=private, landing_pages=landing).items():
            assert np.array_equal(value, base[k]), (method, b, k)
        path = E50 / "clock-ivf-001/raw" / f"{method}_b{b}_L0.meta.json"
        ref = json.loads(read(path).read_text())
        assert peak == ref["vram"] and len(pages) == ref["npages"]
        assert abs(app - ref["app_us"]) < 1e-8
        assert abs(planner.sum() - ref["planner_us"]) < 1e-8
    name = f"{point}_b{b}"
    with (out / (name + ".npz")).open("xb") as f:
        np.savez(f, method=method, config=str(d["config"]), point=point, B=b, recall=d["recall"],
                 invalid=invalid, max_pages=max(lengths),
                 shared_bytes=shared, private_bytes=private, landing_pages=landing, batch=batch,
                 cuts=cuts, pages=pages, pre_us=pre, post_us=post, planner_us=planner,
                 pre_b4_ratio_us=legacy, short_us=projected, short_anchor_us=target,
                 answers=d["answers"], hits=d["hits"], useful_bytes=useful,
                 query_sha256=d["query_sha256"], gt_sha256=d["gt_sha256"], level="L0")
    return dict(name=name, hits=d["hits"].sum(), recall=float(d["recall"]), B=b,
                batches=nb, tail=sizes[-1], rounds=nr, cold=n[:, 0].sum(), full=n[:, 1:].sum(),
                landing_pages=landing, peak_bytes=peak, extra_pool_bytes=extra, invalid=invalid,
                chunks="+".join(map(str, chunks(b,p))), full_short_us=projected[0],
                tail_short_us=projected[-1], planner_us=planner.sum(), app_us=app,
                b4_ratio=b4_ratio, app_b4_ratio_us=legacy.sum()+post.sum(),
                app_linear_us=app+(linear-projected).sum())


def main(out):
    qsha = digest(np.load(read("build/laion-ivf/graph-v1/query.npy"))[:N])
    gt = np.load(read("build/laion-ivf/scale/data/30m.gt.npy"))[256:1280, :10]
    calib = short_calibration()
    with read(E57 / "ivf-cal-004/raw/calibration.csv").open() as f:
        ratios = {(int(r["B"]), int(r["nprobe"])): float(r["ratio"]) for r in csv.DictReader(f)}
    assert len(ratios) == 79 and all(ratios[b,350] == 1. for b in SHAPES[:-1])
    with read(E57 / "ivf-memory-001/raw/memory.csv").open() as f:
        growth = {(int(r["B"]), int(r["p"])): int(r["growth"]) for r in csv.DictReader(f)}
    assert len(growth) == 18 and growth[64,350] == 0
    with np.load(read("build/tier-frontier/rummy/30m.index.npz")) as idx:
        sizes = np.sort(idx["sizes"].astype("i8"))
    assert sizes.sum() == 30_000_000 and len(sizes) == 30720
    # Upper bound on the traffic floor per query. Each scan chunk has >=4 queries.
    floor = (72*sizes[-max(PROBES):].sum()+30720*512*4/4) / 4.8e6
    bases = {(m, b): load(E50 / "ivf-trace-001/raw/traces" / f"{m}_b{b}_L0.npz")
             for m in ("ivf", "fusion") for b in SHAPES}
    anchor = float(load(E55 / "ivf_p350.npz")["short_us"])
    points, uncertainty = [], []
    owners = out / "owners"
    owners.mkdir()
    for p in PROBES:
        for method, width, stop in (("ivf", 256, 256), ("fusion", 32, 96)):
            d = load(E55 / f"{method}_p{p}.npz")
            assert str(d["method"]) == method and str(d["config"]) == f"nprobe={p}"
            assert str(d["query_sha256"]) == qsha and str(d["gt_sha256"]) == digest(gt)
            ids, answers = d["candidates"], d["answers"]
            assert ids.shape == (N, 256) and answers.shape == (N, 10)
            assert (np.diff(np.sort(answers, axis=1), axis=1) > 0).all()
            assert (answers[:, :, None] == ids[:, None, :stop]).any(2).all()
            hits = (answers[:, :, None] == gt[:, None, :]).any(2).sum(1)
            assert np.array_equal(hits, d["hits"]) and hits.sum()/(10*N) == d["recall"]
            if method == "ivf":
                first = d
                cold = recover(p, d, uncertainty)
                with (owners / f"p{p}.npz").open("xb") as f:
                    np.savez(f, cuts=np.r_[0, np.cumsum(list(map(len, cold)), dtype="i8")],
                             pages=np.concatenate(cold))
            else:
                for key in ("candidates", "answers", "short_us"):
                    assert np.array_equal(first[key], d[key])
                for i in range(N//4):
                    assert np.array_equal(first["pages"][first["cuts"][2*i]:first["cuts"][2*i+1]],
                                          d["pages"][d["cuts"][4*i]:d["cuts"][4*i+1]])
            rounds = [cold] + vector_rounds(d, width, stop)
            b4_ratio = float(d["short_us"]) / anchor
            rows = [export(out, bases[method, b], p, b, d, rounds, calib, ratios, b4_ratio, floor, growth)
                    for b in SHAPES]
            assert len({(r["cold"], r["full"]) for r in rows}) == 1
            points.extend(rows)
            print(method, p, len(rows), hits.sum(), rows[0]["cold"], rows[0]["full"], flush=True)
    assert len(points) == 180 and sum(r["max_extra"] for r in uncertainty if r["nprobe"] == 350) == 84
    table(out / "points.csv", points)
    table(out / "ownership_bounds.csv", uncertainty)
    (out / "inputs.json").write_text(json.dumps(dict(query_sha256=qsha, gt_sha256=digest(gt),
        files=INPUTS, numpy=np.__version__), indent=2) + "\n")
    print("PASS 180 L0 traces, including 20 E050 p350 reference traces.", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
