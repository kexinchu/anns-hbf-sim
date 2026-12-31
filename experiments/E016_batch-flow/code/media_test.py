"""CPU-only E016 unit checks. No simulation or experiment metadata is changed.

From the project root:
  env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B \
    experiments/E016_batch-flow/code/media_test.py --real --benchmark-pages 10000000
"""
import argparse
import ctypes as ct
import heapq
import math
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
CLOCK = 3_000_000_000
SENSE, TX, LANDING, DEPTH = 60_000_000, 64_000, 4096, 20_000


def libraries(folder):
    def compile_func(source, name, restype, argtypes, extra=()):
        shared = folder / (name + ".so")
        subprocess.run(["g++", "-Wall", "-Werror", "-O3", "-std=c++17", "-shared",
                        "-fPIC", *extra, str(source), "-o", str(shared)], check=True)
        fn = getattr(ct.CDLL(str(shared)), name)
        fn.argtypes, fn.restype = argtypes, restype
        return fn
    candidate = compile_func(HERE / "media.cpp", "replay", ct.c_double,
                             [ct.c_int, ct.c_void_p, ct.c_void_p])
    reference = compile_func(EXPERIMENTS / "E011_gpu-delivery/code/sink.cpp", "deliver",
                             ct.c_int64, [ct.c_void_p, ct.c_int, ct.c_int, ct.c_uint64],
                             ["-I", str(EXPERIMENTS / "laion-ivf-rabitq/tier-frontier")])
    return candidate, reference


def heap_ticks(pages, ready):
    """Reference with explicit release, sense, link and sink events (no reservations)."""
    events = []
    banks = [0] * 20000
    links = [0] * 16
    free = DEPTH
    now = submitted = sink = delivered = 0
    due = [math.floor(float(t) * CLOCK + .5) for t in ready]
    while events or submitted < len(pages):
        if free and submitted < len(pages) and (not events or due[submitted] < events[0][0]):
            now = max(now, due[submitted])
        else:
            when, kind, channel = heapq.heappop(events)
            assert when >= now
            now = when
            if kind == 0:
                links[channel] = max(links[channel], now) + TX
                heapq.heappush(events, (links[channel], 1, channel))
            elif kind == 1:
                sink = max(sink, now) + LANDING
                heapq.heappush(events, (sink, 2, channel))
            else:
                free += 1
                delivered += 1
        while free and submitted < len(pages) and due[submitted] <= now:
            page = int(pages[submitted])
            bank = page % 20000
            banks[bank] = max(banks[bank], now) + SENSE
            heapq.heappush(events, (banks[bank], 0, page % 16))
            free -= 1
            submitted += 1
        assert 0 <= free <= DEPTH
    assert delivered == len(pages) and free == DEPTH and sink == now
    return now


def main(args):
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        fn, e11 = libraries(Path(folder))
    assert fn(0, None, None) == 0 and math.isnan(fn(-1, None, None))
    assert math.isnan(fn(1, None, None))
    counts = {"E011": 0, "heap": 0, "closed_form": 0, "invalid": 3, "real": 0}

    def check(pages, ready, expected=None, *, simultaneous=False, heap=False):
        p = np.ascontiguousarray(pages, dtype="<i4")
        r = np.ascontiguousarray(ready, dtype="<f8")
        assert p.ndim == 1 and p.shape == r.shape
        got = fn(len(p), p.ctypes.data, r.ctypes.data)
        if expected is not None:
            assert got == expected / CLOCK, (got, expected)
            counts["closed_form"] += 1
        if simultaneous:
            assert np.all(r == r[0])
            reference = e11(p.ctypes.data, len(p), DEPTH, LANDING) + round(float(r[0]) * CLOCK)
            assert got == reference / CLOCK, (got, reference)
            counts["E011"] += 1
        if heap:
            reference = heap_ticks(p, r)
            assert got == reference / CLOCK, (got, reference)
            counts["heap"] += 1
        return got

    for p, r in [([-1], [0.]), ([0, 1], [.1, .01]), ([0], [-.1]), ([1], [np.inf]),
                 ([2], [np.nan]), ([2], [1e20]), ([1, 2, 3], [0., np.nan, .3])]:
        a, b = np.array(p, "<i4"), np.array(r, "<f8")
        assert math.isnan(fn(len(a), a.ctypes.data, b.ctypes.data))
        counts["invalid"] += 1

    one = SENSE + TX + LANDING
    for p, t in [(0, 0.), (2**31-1, 0.125), (6, 10000.)]:
        check([p], [t], round(t * CLOCK) + one, simultaneous=True, heap=True)
    check([2, 2], [0., 0.], one + SENSE, simultaneous=True, heap=True)
    check([2, 18], [0., 0.], one + TX, simultaneous=True, heap=True)
    check([2, 3], [0., 0.], one + LANDING, simultaneous=True, heap=True)
    check([1, 20001], [0., 12.5], int(12.5 * CLOCK) + one, heap=True)
    check([1, 20001], [0., .01], one + SENSE, heap=True)
    check([5, 6, 7], [0., .5, 60000.], 60000 * CLOCK + one, heap=True)
    # These two extra requests share bank zero. The first of them cannot
    # start its sense before the first receiver completion (one full service).
    pages = np.r_[np.arange(DEPTH), [20000, 40000]]
    check(pages, np.zeros(len(pages)), 2 * one + SENSE, simultaneous=True, heap=True)
    check(pages, np.r_[np.zeros(DEPTH), np.full(2, one/CLOCK)],
          2 * one + SENSE, heap=True)

    rng = np.random.default_rng(16035)
    for size in (1, 8, 250, 19999, 20000, 20001, 50135, 129801):
        p = rng.integers(0, 7500000, size, dtype="i4")
        check(p, np.full(size, .25), simultaneous=True)
        boundaries = np.linspace(0, size, 7, dtype=int)
        starts = np.array([0., 1.3e-7, .0015, .013, .04, .5])
        r = np.repeat(starts, np.diff(boundaries))
        check(p, r, heap=True)
    for size in [15, 500, 35000, 70123]:
        p = rng.integers(0, 20_000_000, size, dtype="i4")
        r = np.cumsum(rng.integers(0, 5000, size, dtype="i8")) / CLOCK
        check(p, r, heap=True)
    for shape in [np.arange(55000) * 20000, np.arange(55000) * 16]:
        check(shape, np.zeros(len(shape)), simultaneous=True, heap=True)
    if args.real:
        archive = EXPERIMENTS / "E012_bandwidth-prefetch/results/replay-001/raw/pages.npz"
        with np.load(archive) as data:
            for key, off in (("ascending", "offsets"), ("aligned", "aligned_offsets")):
                pages, offsets = data[key], data[off]
                sizes = np.diff(offsets)
                for j in sorted({0, 23, 126, 255, 256, 395, 511, int(sizes.argmin()), int(sizes.argmax())}):
                    p = pages[offsets[j]:offsets[j+1]]
                    check(p, np.zeros(len(p)), simultaneous=True)
                    if j in (0, 511):
                        r = np.repeat([0., .011, .024, .05], np.diff(np.linspace(0,len(p),5,dtype=int)))
                        check(p, r, heap=True)
                    counts["real"] += 1

    print("PASS", counts, flush=True)
    if args.benchmark_pages:
        p = np.sort(rng.integers(0, 7500000, 65536, dtype="i4"))
        r = np.repeat(np.arange(8, dtype="f8") * .003, 8192)
        check(p, r, heap=True)
        calls = math.ceil(args.benchmark_pages/len(p))
        start = perf_counter()
        for _ in range(calls):
            out = fn(len(p), p.ctypes.data, r.ctypes.data)
        elapsed = perf_counter()-start
        print("CPU simulator only:", len(p)*calls, "pages,", round(elapsed,4), "seconds,",
              round(len(p)*calls/elapsed/1e6,3), "million pages/s; sampled batch", out, "ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="also check existing LAION traces")
    parser.add_argument("--benchmark-pages", type=int, default=0)
    main(parser.parse_args())
