"""Run real request code at each stage of the shared simulated HBF service."""
import argparse
import copy
import ctypes
import json
import time
from pathlib import Path

import cupy as cp
import numpy as np
from greenlet import getcurrent, greenlet

from bench import Bench
from phase_trace import FixturePages
from service import OUT, small
from spill import Spill
from stages import MODES, Monitor, ROOT as TRACES

WORK = Path("build/cube_scale")


def fixture(n):
    p = {1: 20, 10: 200, 30: 480}[n]
    base = Spill(n) if n == 30 else small(n)
    base.params = {"fixed": (p, 256)}
    if n == 30:
        base.freeze_short(p)
        short = np.load(OUT / f"{n}m.p{p}.k512.short.npy")
        base.ext = FixturePages(base.ext, np.unique(short[short >= base.hot_rows] // 8))
        ids = base.frozen_final[0].get()
    else:
        with np.load(OUT / f"{n}m.p{p}.shared.npz") as f:
            ids = f["ids"]
            base.frozen_final = cp.asarray(ids), cp.asarray(f["approx"])
    base.raw = FixturePages(base.raw, np.unique(ids // 4))
    return base, np.load(OUT / f"{n}m.strict.answers.npy")


class Slot:
    def __init__(self, base, index, expected, trace):
        self.base, self.expected, self.d = base, expected, trace
        self.b = int(trace["b"])
        self.mode = MODES[str(trace["mode"])]
        self.ep = ep = copy.copy(base)
        ep.gq = cp.empty((self.b, 512), "f4")
        if base.count != 30:
            def search(start, b, p, r):
                Bench.search(ep, start, b, p, r)
                return tuple(a[start:start+b] for a in base.frozen_final)
            ep.search = search
        span = int(trace["max_wave_pages"])
        offset = index * span
        if offset + span <= len(base.stage):
            ep.stage = base.stage[offset:offset+span]
        else:
            ep.stage = cp.empty((span, *base.stage.shape[1:]), base.stage.dtype)
        # The single executor copies one staged response at a time, before the
        # next resumption. Each slot has private GPU pages throughout its life.
        ep.host = base.host[:span]
        ep.stream = ep.hbf = self
        self.thread = None

    def reset(self, cold):
        pass

    def synchronize(self):
        self.base.stream.synchronize()
        self.syncs += 1
        if self.syncs % 2:
            self.before_fixture = time.perf_counter_ns()
        else:
            self.started = time.perf_counter_ns()

    def estimate(self, ptr, n, stats):
        elapsed = (self.before_fixture - self.started) / 1e6
        left, right = self.bounds[self.syncs//2]
        actual = np.ctypeslib.as_array((ctypes.c_int32 * n).from_address(ptr))
        if not np.array_equal(actual, self.d["pages"][left:right]):
            raise RuntimeError(f"Page trace mismatch in row {self.row}, sync {self.syncs}")
        getcurrent().parent.switch(elapsed)
        return 0

    def request(self):
        self.started = time.perf_counter_ns()
        _, ids, _, _ = self.ep.request(256+self.b*self.row, self.b, self.mode)
        elapsed = (time.perf_counter_ns() - self.started) / 1e6
        if self.syncs != 2*len(self.bounds) or not np.array_equal(
                ids, self.expected[self.b*self.row:self.b*(self.row+1)]):
            raise RuntimeError(f"Results differ for row {self.row}")
        return elapsed

    def step(self, job, row, stage):
        if stage == 0:
            assert self.thread is None or self.thread.dead
            self.row, self.job, self.syncs = row, job, 0
            bounds = self.d["wave_offsets"][row]
            self.bounds = bounds[bounds[:, 1] > bounds[:, 0]]
            self.thread = greenlet(self.request)
        assert self.job == job and self.row == row
        duration = self.thread.switch()
        assert duration > 0
        return duration


def run_group(args, loaded=None):
    from cube import prepare, run
    from sweep import arrivals
    if loaded is None:
        monitor = Monitor()
        monitor.wait_idle()
        base, expected = fixture(args.size)
    else:
        monitor, base, expected = loaded
    with np.load(TRACES/f"{args.size}m.{args.design}.b{args.batch}.npz") as f:
        d = dict(f)
    prepared = prepare(d)
    slots = [Slot(base, i, expected, d) for i in range(args.workers)]
    base.memory()
    counts = np.zeros(d["gpu_ms"].shape[1], dtype=int)
    totals = np.zeros_like(counts, dtype=float)
    def callback(slot, group, row, stage):
        duration = slots[slot].step(group, row, stage)
        counts[stage] += 1
        totals[stage] += duration
        return duration
    # Warm without substituting synthetic rows or changing the arrival process.
    for i in range(3):
        s = slots[0]
        s.step(-1, i, 0)
        for k in range(1, len(s.bounds)+1):
            s.step(-1, i, k)
    base.memory()
    dest = WORK/"live"
    dest.mkdir(exist_ok=True)
    for rate in args.rates:
        for seed in args.seeds:
            path = dest/f"{args.size}m.{args.design}.{args.policy}.b{args.batch}.w{args.workers}.r{rate:g}.s{seed}.{args.seconds:g}s.json"
            if path.exists():
                continue
            stamps, rows = arrivals(args.batch, rate, seed, args.seconds)
            groups = len(rows)
            while True:
                counts.fill(0)
                totals.fill(0.)
                monitor.wait_idle()
                first = len(monitor.samples)
                result = run(prepared, stamps, rows, args.workers, args.policy, callback=callback)
                base.memory()
                samples = monitor.samples[first:]
                if all(other == 0 for _, other in samples):
                    break
                print("Retrying after another GPU process appeared", flush=True)
            result.update(size_m=args.size, design=args.design, b=args.batch, workers=args.workers,
                          policy=args.policy, offered_qps=rate, seed=seed, seconds=args.seconds,
                          gpu_peak_gib=base.peak/2**30, recall=float(d["recall"]),
                          gpu_stage_ms_per_batch=(totals/groups).tolist(),
                          gpu_checks=len(samples), gpu_stage_executions=counts.tolist())
            # The controller may expose per-job arrays for diagnostics.
            result = {k:v for k,v in result.items() if not isinstance(v, np.ndarray)}
            path.write_text(json.dumps(result, default=lambda a:a.item(), indent=2))
            print(path, result["completed_qps"], result["mean_ms"], flush=True)
    if loaded is None:
        monitor.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int)
    parser.add_argument("design", choices=("fixed", "feedback"))
    parser.add_argument("policy", choices=("serial", "natural", "paired"))
    parser.add_argument("batch", type=int)
    parser.add_argument("workers", type=int)
    parser.add_argument("rates", type=float, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[12933,84519])
    parser.add_argument("--seconds", type=float, default=8.)
    run_group(parser.parse_args())
