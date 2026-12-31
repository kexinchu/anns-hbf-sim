"""Independent, read-only E049 audit. Run with Python 3.12 and NumPy, without -O."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

assert __debug__, "Run without -O"
E = Path(__file__).resolve().parents[1]
ROOT = E.parents[1]
P = E.parent / "E047_h200-comparison"
RUN = E / "results/serial-001"
RAW = RUN / "raw"
N = 1024
GIB = 2**30
MS = 3_000_000_000  # ticks per millisecond
PRICES = E.parent / "E046_motivation-sg3/results/price-002/raw/prices.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


@lru_cache(None)
def record(directory):
    meta = read(directory / "run.json")
    assert meta["status"] == "completed" and meta["exit_code"] == 0
    return meta["raw_sha256"]


def archived(path):
    run = next(p.parent for p in path.parents if p.name == "raw")
    h = digest(path)
    assert h == record(run)[str(path.relative_to(ROOT))], path
    return h


def table(path, all_w=False):
    with path.open() as f:
        rows = [row for row in csv.DictReader(f) if not all_w or row["W"] == "1"]
    keyed = {row["label"]: row for row in rows}
    assert len(rows) == len(keyed), path
    return keyed


def match(row, **fields):
    for key, expected in fields.items():
        value = row[key]
        if isinstance(expected, str):
            ok = value == expected
        else:
            ok = math.isclose(float(value), expected, rel_tol=1e-12, abs_tol=1e-10)
        assert ok, (row["label"], key, value, expected)


def verify_queue(h, z):
    """Decode the complete packed SQ in chunks and compare with logical input order."""
    rec_file = ROOT / h["sq_input"]
    assert archived(rec_file) == h["sq_sha"]
    rec = read(rec_file)
    assert rec["path"] == h["sq_file"] and rec["pages"] == h["npages"]
    assert rec["cuts"] == hashlib.sha256(z["cuts"].astype("<i8").tobytes()).hexdigest()
    path = ROOT / rec["path"]
    assert path.stat().st_size == h["npages"] * 4
    packed, logical = hashlib.sha256(), hashlib.sha256()
    if "spans" in z:
        spans = z["spans"].astype("i8")
        ends = spans[:, 1].cumsum()
        assert ends[-1] == h["npages"] and spans[:, 1].min() > 0
        # Page at position i is i + (logical start - cumulative span start).
        offsets = spans[:, 0] + spans[:, 1] - ends
    else:
        pages = z["pages"]
        assert len(pages) == h["npages"]
    with path.open("rb") as stream:
        pos = 0
        while chunk := stream.read(4 * 2**20):
            packed.update(chunk)
            q = np.frombuffer(chunk, "<u4")
            decoded = (q >> 6) * 16 + (q & 15)
            logical.update(decoded)
            stop = pos + len(q)
            if "spans" in z:
                lo, hi = ends.searchsorted([pos, stop - 1], side="right")
                limits = np.r_[pos, ends[lo:hi], stop]
                expected = np.repeat(offsets[lo:hi+1], np.diff(limits)) + np.arange(pos, stop)
            else:
                expected = pages[pos:stop]
            assert np.array_equal(decoded, expected), path
            pos = stop
    assert packed.hexdigest() == h["packed"] == rec["packed"] and logical.hexdigest() == rec["logical"]


def ftl_prices(cal, operation, sizes):
    xs, ys = [], []
    for point in cal:
        n = point["n"]
        median = statistics.median(point[operation])
        blocks = math.ceil(n / 256)
        cap = 67 / 14.56128
        speedup = min(cap, max(1., cap * 24 / 132 * min(132, blocks) / min(24, blocks)))
        xs.append(n)
        ys.append(min(median, max(1., median / speedup)))
    count, tail = np.divmod(sizes, 524288)
    return count * ys[-1] + np.interp(tail, [0] + xs, [0] + ys)


def check_costs(old, new, z, h, cal):
    sizes = np.diff(z["cuts"].astype("i8"))
    assert np.array_equal(old[:, 0], sizes) and np.array_equal(old[:, 1], z["batch"])
    assert h["npages"] == sizes.sum() and h["rounds"] == len(old)
    assert np.all(np.diff(old[:, 1]) >= 0) and np.array_equal(np.unique(old[:, 1]), np.arange(h["nb"]))
    assert old.shape == new.shape == (h["rounds"], 8)
    assert not np.any(new[:, 4:6]) and np.array_equal(old[:, :4], new[:, :4])
    for j, stage in enumerate(("pre", "overlap", "post")):
        extra = 0 if j == 1 else ftl_prices(cal, ("sq", "", "cq")[j], sizes)
        if j != 1:
            assert math.isclose(float(extra.sum()), h[("sq_us", "", "cq_us")[j]], rel_tol=1e-12)
        host = z.get(stage + "_host_us", np.zeros(len(old)))
        assert math.isclose(float(host.sum()), h[stage + "_host_us"], rel_tol=1e-12)
        for lane, bandwidth in enumerate((4.8e6, 1.8e6)):
            floor = host + z[stage + "_bytes"] / bandwidth
            charge = np.rint(3e6 * (extra + np.maximum(z[stage + "_us"], floor)))
            assert np.array_equal(old[:, 2 + j * 2 + lane], charge), (h["name"], stage, lane)
    delta = new[:, 6:8] - old[:, 6:8]
    bounds = np.r_[0, np.flatnonzero(np.diff(old[:, 1])) + 1, len(old)]
    for i, j in zip(bounds[:-1], bounds[1:]):
        # Directly compare the delivered round with the source of each old score.
        if h["method"] == "rummy":
            assert not old[i, 4:6].any() and not delta[j-1].any()
            assert np.array_equal(delta[i:j-1], old[i+1:j, 4:6])
        elif h["method"] == "bang":
            assert np.array_equal(delta[i:j], old[i:j, 4:6])
        else:
            assert np.array_equal(new[i:j], old[i:j])
        assert np.array_equal(old[i:j, 2:].reshape(-1, 2).sum(0), new[i:j, 2:].reshape(-1, 2).sum(0))
    return np.add.reduceat(new[:, 2] + new[:, 6], bounds[:-1])


def check_spann_paths():
    """Compare the auxiliary W2 and optimized E039 rows outside the selection set."""
    with (E / "analysis/spann_paths.csv").open() as f:
        rows = list(csv.DictReader(f))
    ref = table(RAW / "parent.csv")
    remaining = {("E047", b, w, "one per batch") for b, w in ((64, 1), (160, 1), (64, 2), (80, 2))}
    remaining.update(("E039", 64, w, s) for w, s in ((1, "1"), (1, "2"), (2, "2")))
    for row in rows:
        source, b, w, slots = row["path"], int(row["B"]), int(row["W"]), row["active_slots"]
        remaining.remove((source, b, w, slots))
        row["label"] = f"{source} B{b} W{w} S{slots}"
        if source == "E047":
            r = ref[f"spann_b{b}_w{w}"]
            match(row, heads="35", **{k:float(r[k]) for k in
                  ("recall", "qps", "mean_ms", "pages_q", "useful_GBs", "wire_GBs", "any_pct")})
            continue
        lengths = []
        wall = pages = wire = 0
        for rep in range(2):
            key = f"w{w}s{slots}-r{rep}"
            root = E.parent / "E039_gpu-ftl-sg3/results/pipeline-001/raw" / key
            measured = (P / "results/anchor-001/raw" / f"r{rep}" if w == 2 else
                        E.parent / "E046_motivation-sg3/results/serial64-001/raw" / key)
            assert archived(root / "groups.csv") == archived(measured / "groups.csv")
            with (root / "groups.csv").open() as f:
                groups = list(csv.DictReader(f))
            assert len(groups) == 32
            lengths.extend(int(y["end"]) - int(x["admit"]) for x,y in zip(groups[::2], groups[1::2]))
            for folder in (root, measured):
                archived(folder / "stats.json")
            d = read(measured / "stats.json")
            assert all(d[k] == v for k,v in read(root / "stats.json").items())
            assert d["peak_slots"] == int(slots) and d["gpu_sq"] and d["drained"]
            assert d["rx_ticks"] == d["pages"] * 4096 and d["cache_hits"] == 0
            wall += d["wall_ticks"]
            pages += d["pages"]
            wire += d["wire_any_ps"]
        # E047's independently reviewed fixed recall and useful bytes for this layout.
        match(row, heads="93/38", recall=9742/10240, qps=2*N*3e12/wall,
              mean_ms=statistics.mean(lengths)/MS, pages_q=pages/(2*N),
              useful_GBs=44700344*2*N*3000/wall, wire_GBs=pages*4096*3000/wall, any_pct=300*wire/wall)
    assert not remaining
    print("PASS: seven supplementary SPANN rows, excluded from the strict W1 selection.")


def main():
    receipt = record(RUN)
    assert set(receipt) == {str(p.relative_to(ROOT)) for p in RAW.rglob("*") if p.is_file()}
    for path, expected in receipt.items():
        assert digest(ROOT / path) == expected, path
    manifest = read(RAW / "manifest.json")
    assert archived(ROOT / manifest["exe"]) == manifest["executable"]
    assert digest(P / "analysis/main/grid.csv") == manifest["parent_sha"] == digest(RAW / "parent.csv")
    parents = table(RAW / "parent.csv", all_w=True)
    grid = table(E / "analysis/grid.csv")
    shapes = {r["label"]: r for r in manifest["shapes"]}
    assert len(manifest["shapes"]) == len(shapes) == 73 and parents.keys() == grid.keys() == shapes.keys()
    print("Archive hashes verified:", len(receipt), "files. Source grid and simulator match E047.")
    truth = np.load(ROOT / "build/laion-ivf/scale/data/30m.gt.npy")[256:1280, :10]
    assert hashlib.sha256(truth.tobytes()).hexdigest() == "e5892f7430bd2faeb52c1b38b36b6899739d012e6964efd9117001b354c0ca16"
    queries = np.load(ROOT / "build/laion-ivf/graph-v1/query.npy", mmap_mode="r")[:N]
    assert hashlib.sha256(queries.tobytes()).hexdigest() == "cbd05e552a87abbca24c724a1acb84d5595d83b5c4afca688c648d967779f05b"
    answers = {"bang": np.fromfile(ROOT / "build/tier30/graph/test.L77.r3.m2.ids", "<u8").reshape(N, 10)}
    cal, cal_digest = read(PRICES), archived(PRICES)
    counts, status, totals = Counter(), Counter(), Counter()
    choices, replay_files = {}, set()
    for label, orig in parents.items():
        m, B, rid = orig["method"], int(orig["B"]), orig["run"]
        key = f"{m}_b{B}"
        assert label == key + "_w1"
        row, info = grid[label], shapes[label]
        assert (m, B, rid) == (info["method"], info["B"], info["parent"])
        src = P / "results" / rid / "raw"
        header, path = src / (key + ".json"), src / (key + ".txt")
        assert archived(header) == info["header"] and header == ROOT / info["source"]
        h = read(header)
        nb = math.ceil(N / B)
        assert (m, B, nb, cal_digest) == (h["method"], h["B"], h["nb"], h["price_sha"])
        assert archived(path) == h["table_sha"] == info["table"]
        old = np.loadtxt(path, dtype="i8", ndmin=2)
        assert old[:, 4].sum() == info["overlap"]
        changed = bool(old[:, 4:6].any())
        assert changed == (m in ("rummy", "bang"))
        if changed:
            replay_files.update([key + ".txt", label + ".json"])
        new = np.loadtxt(RAW / (key + ".txt"), dtype="i8", ndmin=2) if changed else old
        assert archived(ROOT / h["source"]) == h["source_sha"]
        with np.load(ROOT / h["source"]) as z:
            assert (str(z["method"]), int(z["B"])) == (m, B)
            verify_queue(h, z)
            costs = check_costs(old, new, z, h, cal)
            if "answers" in z:
                assert np.array_equal(answers.setdefault(m, z["answers"]), z["answers"])
            ans = answers[m]
            assert ans.shape == (N, 10) and np.all(np.diff(np.sort(ans.astype("i8")), axis=1) > 0)
            recall = (ans[:, :, None] == truth[:, None, :]).any(axis=2).mean()
            assert .95 <= recall <= .953 and recall == h["recall"] == float(z["recall"])
            assert h["useful"] == z["useful_bytes"].sum() and len(z["useful_bytes"]) == nb
            assert h["shared"] == int(z["shared_bytes"]) and h["private"] == int(z["private_bytes"])
        assert h["sqcq"] == int(old[:, 0].max()) * 32
        vram = h["shared"] + h["private"] + h["sqcq"]
        if m == "rummy":
            assert old[:, 0].max() <= 8192 and h["private"] >= 2 * 8192 * 4096
            vram -= 8192 * 4096
        action = "vram" if vram > 7 * GIB else ("replay" if changed else "unchanged")
        assert action == info["action"]
        counts[action] += 1
        totals["SQ entries"] += h["npages"]
        totals["rounds"] += len(old)
        first = np.r_[True, np.diff(old[:, 1]) != 0]
        cold = int(old[first, 0].sum()) * 4096 if m in ("ivf", "fusion") else 0
        assert cold == h["long_bytes"]
        match(row, method=m, B=B, W=1, action=action, parent_run=rid, tail=N%B, recall=recall,
              run="serial-001" if changed else rid, vram_GiB=vram / GIB, pages_q=h["npages"]/N,
              rounds_batch=len(old)/nb, useful_Bq=h["useful"]/N, codes_Bq=cold/N,
              ftl_us_batch=(h["sq_us"]+h["cq_us"])/nb,
              host_us_batch=sum(h[s+"_host_us"] for s in ("pre", "overlap", "post"))/nb)
        if action == "vram":
            assert orig["status"] == row["status"] == "vram"
            assert not any(row[k] for k in ("qps","mean_ms","p99_ms","wire_GBs","useful_GBs","full_mean_ms","any_pct"))
            status["vram"] += 1
            continue
        baseline = src / (label + ".json")
        assert archived(baseline) == info["original"]
        native = read(baseline)
        d = read(RAW / (label + ".json")) if changed else native
        for k in ("nominal", "live_time", "rx", "wire_sum_ps", "wire_any_ps", "sense", "hits", "peak_qd", "pages"):
            assert d[k] == native[k], (label, k)
        n, wall = d["pages"], d["wall"]
        assert wall == info["wall"] and d["gpu"] == d["nominal"] == costs.sum()
        gap = wall - int(costs.sum()) - d["live_time"]
        assert 0 <= gap <= 2 * len(new), (label, gap)
        assert n == h["npages"] == d["sense"] + d["hits"] and d["rx"] == n * 4096
        assert 0 < d["peak_qd"] <= min(20000, old[:, 0].max())
        wire = n * 21334
        any_ps = d["wire_any_ps"]
        assert wire == d["wire_sum_ps"] and wire <= 16 * any_ps and 3 * any_ps <= d["live_time"]
        batches = d["batches"]
        assert len(batches) == nb and batches[0][0] == 0 and batches[-1][1] == wall
        assert all(a[1] == b[0] for a, b in zip(batches, batches[1:]))
        lengths = [end - start for start, end in batches]
        assert sum(lengths) == wall and np.all(lengths >= costs)
        actual = [lengths[i // B] for i in range(N)]
        mean = sum(actual) / (N * MS)
        full = statistics.mean(lengths[:N//B]) / MS
        p99 = sorted(actual)[math.ceil(.99 * (N - 1))] / MS
        outcome = "pass" if mean <= 10 else "latency"
        status[outcome] += 1
        qps = N * 3e12 / wall
        prev = N * 3e12 / native["wall"]
        match(orig, qps=prev, recall=recall)
        match(row, status=outcome, qps=qps, mean_ms=mean, p99_ms=p99, full_mean_ms=full,
              interval_ms=wall / (nb*MS), wall_ms=wall/MS, useful_GBs=h["useful"]*3000/wall,
              wire_GBs=n*4096*3000/wall, long_GBs=cold*3000/wall, any_pct=300*any_ps/wall,
              channel_pct=300*wire/(16*wall), channels_when_active=wire/any_ps,
              gpu_and_control_pct=100*d["gpu"]/wall, rx_pct=100*d["rx"]/wall,
              inflight_pct=100*d["live_time"]/wall, peak_qd=d["peak_qd"], no_wait_qps=N*3e12/d["gpu"],
              gpu_ms=d["gpu"]/MS, contention_ms=0., any_ms=any_ps/1e9, exposed_ms=(wall-d["gpu"])/MS,
              ack_hash=str(d["ack_hash"]), hits=d["hits"], native_w1_qps=prev, qps_change_pct=100*(qps/prev-1))
        totals["batches"] += nb
        totals["simulated pages"] += n
        if changed:
            totals["repriced pages"] += n
        choices[label] = (m, B, qps, mean, full, prev)
    assert replay_files == {p.name for p in RAW.glob("*_b*")}
    print("Accounting:", dict(counts), dict(status), dict(totals))
    for name in ("best", "full_fit", "b4", "b64"):
        keys = []
        for method in sorted(answers):
            candidates = {k:v for k,v in choices.items() if v[0] == method}
            if name.startswith("b") and name != "best":
                key = next(k for k,v in candidates.items() if v[1] == int(name[1:]))
            else:
                eligible = [k for k,v in candidates.items() if v[3] <= 10 and (name == "best" or v[4] <= 10)]
                key = max(eligible, key=lambda k: candidates[k][2])
            keys.append(key)
            print(f"{name:8s} {key:18s} {choices[key][2]:10.3f} QPS  "
                  f"mean={choices[key][3]:.6f} full={choices[key][4]:.6f} "
                  f"useful={float(grid[key]['useful_GBs']):.4f} GB/s any={float(grid[key]['any_pct']):.4f}%")
        assert table(E / "analysis" / (name + ".csv")) == {k:grid[k] for k in keys}
        if name == "best":
            assert any(abs(choices[k][2]/choices[k][5] - 1) > .01 for k in keys)
            for k in keys:
                print(k, "strict vs same-width W1 change (%)", round(float(grid[k]["qps_change_pct"]), 5))
    print("PASS: E049 serial-001 and all five serial tables. H076 rejected.")
    check_spann_paths()


if __name__ == "__main__":
    main()
