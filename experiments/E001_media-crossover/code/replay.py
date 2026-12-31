"""Replay real 30M demand barriers, varying one controller parameter at a time."""
from pathlib import Path
import ctypes
import csv
import hashlib
import heapq
import json
import subprocess
import sys
import tempfile

import numpy as np

EXP = Path("experiments/E001_media-crossover")
TIER = Path("experiments/laion-ivf-rabitq/tier-frontier")
STREAM = TIER.parent / "scale256/stream30"
SPANN = Path("build/tier30/spann")
CFG = json.loads((EXP / "configs/grid.json").read_text())
Q = CFG["queries"]
B = CFG["batch"]
N = Q // B
DEFAULT = CFG["default_qd"], CFG["default_gbs"]
FILE_SHA = {}


def record(path):
    FILE_SHA[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def engine(temp):
    # Reuse the production event loop by making only its two resource knobs
    # runtime inputs. Time unit 1/(3*GB/s) ns represents every tested rate exactly.
    text = record(TIER / "spann30_media.cpp").read_text()
    changes = {
        "constexpr int qd = 20'000;": "",
        "constexpr Tick sense = 60'000;": "",
        "constexpr Tick transfer = 64;": "",
        "int ranges) {": """int ranges, int qd, int gbs) {
    const Tick sense = Tick{60000} * gbs;
    const Tick transfer = Tick{3} * 4096 * channels;""",
    }
    for old, new in changes.items():
        assert text.count(old) == 1
        text = text.replace(old, new)
    src = temp / "rates.cpp"
    src.write_text(text)
    FILE_SHA["generated:rates.cpp"] = hashlib.sha256(src.read_bytes()).hexdigest()
    output = temp / "rates.so"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Werror", "-O3", "-shared",
                    "-fPIC", str(src), "-o", str(output)], check=True)
    dll = ctypes.CDLL(str(output))
    fn = dll.demand_ticks
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 3
    fn.restype = ctypes.c_int64
    return fn


def simple_heap(starts, ends, depth, rate):
    """Reference scheduler; each page holds credit through link completion."""
    events = []
    unit_at = {}
    channel_at = [0] * 16
    t = 0
    pages = (p for a, b in zip(starts, ends) for p in range(a, b))
    credits = depth
    while True:
        while credits:
            page = next(pages, None)
            if page is None:
                break
            bank = page % 20000
            unit_at[bank] = max(t, unit_at.get(bank, 0)) + 60000 * rate
            heapq.heappush(events, (unit_at[bank], page % 16))
            credits -= 1
        if not events:
            return t
        t, ch = heapq.heappop(events)
        if ch < 16:
            channel_at[ch] = max(channel_at[ch], t) + 196608
            heapq.heappush(events, (channel_at[ch], 16))
        else:
            credits += 1


def ranges(start, end):
    a, b = [np.ascontiguousarray(col, dtype="i8") for col in (start, end)]
    assert len(a) == len(b) and len(a) and (a >= 0).all()
    assert (b > a).all() and (b[:-1] <= a[1:]).all()
    return a, b


def spann(directory, width):
    with np.load(record(SPANN / "directory.npz")) as f:
        index = f["offsets"]
        np.testing.assert_array_equal(np.diff(index), (f["counts"].astype("i8") * 1028 + 4095) // 4096)
    root = SPANN / directory
    with np.load(record(root / f"p{width}.npz")) as f:
        answers = f["answers"]
        stats, offsets, lists = f["data"], f["offsets"], f["page_lists"]
        heads, active = f["selected_heads"], f["active"]
    with record(root / "frontier.csv").open() as fp:
        meta = next(row for row in csv.DictReader(fp) if row["setting"] == f"lists={width}")
    assert float(meta["peak_gib"]) <= CFG["memory_limit_gib"]
    barriers = []
    for i, row in enumerate(stats):
        assert (row[0], row[1]) == (i // N, (i % N) * B)
        span = slice(i * B, (i + 1) * B)
        selected = lists[offsets[i]:offsets[i + 1]]
        np.testing.assert_array_equal(np.unique(heads[span][active[span]]), selected)
        a, b = ranges(index[selected], index[selected + 1])
        assert np.sum(b - a) == row[6] and row[7] == 1
        barriers.append([(a, b)])
    return answers, stats[:, 3:5].sum(1), barriers, stats[:, 5:6], meta


def ivf(root, temp):
    with np.load(record(root / "30m.p350.w256.n1024.npz")) as f:
        answers, candidates = f["answers"], f["candidates"]
        control, offsets, ids = f["gpu_sw_ms"], f["offsets"], f["pages"]
        assert float(f["peak_gib"]) <= CFG["memory_limit_gib"]
    with record(root / "ivf.csv").open() as fp:
        meta = next(row for row in csv.DictReader(fp) if
                    (row["size_m"], row["nprobe"], row["width"]) == ("30", "350", "256"))
    sys.path.insert(0, str(STREAM))
    record(STREAM / "media.cpp")
    record(STREAM / "media.py")
    import media
    media.BUILD = temp / "reference"
    barriers = []
    reference = []
    for i in range(len(control)):
        start, cut, end, last = offsets[i * 3:i * 3 + 4]
        cold, raw = ids[start:cut], ids[cut:end]
        assert end == last and cold.min() >= media.COLD
        selected = candidates[i * B:(i + 1) * B]
        assert np.all(np.diff(np.sort(selected, axis=1), axis=1) > 0)
        np.testing.assert_array_equal(np.unique(selected // 4), raw)
        barriers.append([ranges(cold, cold + 1), ranges(raw, raw + 1)])
        reference.append([cold, raw, None])
    trace = media.prepare(control, [[None] * 3 for _ in control], reference)
    result = media.run(trace, np.zeros((len(control), B)), np.arange(len(control)),
                       1, prefetch=False, trim=0, per_group=True)
    nominal = np.column_stack([result['groups'][key + '_stall_ms'] for key in ('cold', 'raw')])
    return answers, control.sum(1), barriers, nominal, meta


def simulate(fn, barriers, qd, rate, check):
    ticks = np.empty((len(barriers), len(barriers[0])), dtype="i8")
    for i, batch in enumerate(barriers):
        for j, (a, b) in enumerate(batch):
            ticks[i, j] = fn(a.ctypes.data, b.ctypes.data, len(a), qd, rate)
            if check and i in (0, len(barriers) - 1):
                assert ticks[i, j] == simple_heap(a, b, qd, rate)
    return ticks / (rate * 3_000_000)


def sweep(raw, fn, name, trace, truth):
    answers, control, barriers, nominal, meta = trace
    reps = int(meta["repeat"])
    assert len(control) == N * reps and answers.shape == (Q * reps, 10)
    assert (np.diff(np.sort(answers, axis=1), axis=1) > 0).all()
    hits = (answers[:, :, None] == np.tile(truth, (reps, 1))[:, None, :]).any(1)
    recall = hits.mean()
    assert recall >= CFG["recall_min"] and np.isclose(recall, float(meta["recall"]))
    pages = np.array([[np.sum(b - a) for a, b in batch] for batch in barriers])
    assert np.isclose(pages.sum() / (Q * reps), float(meta.get("pages_q", meta.get("pages_per_query"))))
    grid = [DEFAULT]
    grid.extend((d, DEFAULT[1]) for d in CFG["qd"] if d != DEFAULT[0])
    grid.extend((DEFAULT[0], r) for r in CFG["aggregate_gbs"] if r != DEFAULT[1])
    observations = []
    for qd, rate in grid:
        check = (qd, rate) in [DEFAULT, (64, 3072), (368, 3072), (20000, 16), (20000, 70)]
        waits = simulate(fn, barriers, qd, rate, check)
        if (qd, rate) == DEFAULT:
            np.testing.assert_allclose(waits, nominal, atol=1e-10, rtol=0)
            assert np.isclose((Q * reps * 1000) / (control.sum() + waits.sum()), float(meta["qps"]), rtol=1e-9)
        observations.append(waits)
    np.savez_compressed(raw / f"{name}.npz", grid=grid, wait_ms=observations,
                        pages=pages, gpu_control_ms=control, hits=hits, nominal_ms=nominal)
    print(name, "configs", len(grid), "batches", len(barriers), "recall", recall,
          "nominal barriers matched", nominal.size, "heap cases", 10 * nominal.shape[1], flush=True)


def main(raw):
    assert (CFG["page_bytes"], CFG["sense_us"], CFG["units"], CFG["channels"],
            CFG["inflight_batches"], DEFAULT) == (4096, 20, 20000, 16, 1, (20000, 3072))
    q = np.load(record(Path("build/laion-ivf/graph-v1/query.npy")))[:Q]
    query_hash = hashlib.sha256(q.tobytes()).hexdigest()
    assert query_hash.startswith("cbd05e552a87abbc")
    FILE_SHA["slice:queries"] = query_hash
    truth = np.load(record(Path("build/laion-ivf/scale/data/30m.gt.npy")))[256:256 + Q]
    assert truth.shape == (Q, 10)
    FILE_SHA["slice:truth"] = hashlib.sha256(truth.tobytes()).hexdigest()
    with tempfile.TemporaryDirectory(dir=raw) as work:
        temp = Path(work)
        fn = engine(temp)
        sweep(raw, fn, "ivf350", ivf(Path("build/tier-frontier/ivf"), temp), truth)
        sweep(raw, fn, "ivf350-repeat", ivf(Path("build/tier30/ivf-sensitivity"), temp), truth)
        for name, directory, width in [
            ("spann35", "staged", 35), ("spann40", "staged", 40),
            ("spann34-solo", "staged-only34", 34), ("spann34-file", "isolated-p34", 34)
        ]:
            sweep(raw, fn, name, spann(directory, width), truth)
    (raw / "input-sha256.json").write_text(json.dumps(FILE_SHA, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
