"""Evaluate a common open-arrival trace with exact drained W=1 service times."""
import json
from pathlib import Path
import numpy as np

ARCHIVE = Path("build/delta30/epilogue")
OUT = Path("build/bank30/results")
SEEDS = (12933, 84519)
BASE_RATE = 750
TICKS_PER_MS = 3_000_000


def latencies(arrivals, service):
    """FCFS batching waits until the fourth query arrives. No cross-batch work in flight."""
    batch_arrival = np.rint(arrivals[:, -1] * TICKS_PER_MS).astype("i8")
    cumulative = np.cumsum(np.rint(service * TICKS_PER_MS).astype("i8"))
    done = cumulative + np.maximum.accumulate(batch_arrival - np.r_[0, cumulative[:-1]])
    return done / TICKS_PER_MS


def point(arrivals, service, target, base_rate=BASE_RATE):
    scaled = arrivals * base_rate / target
    cut = len(service) // 5
    done = latencies(scaled, service)
    t = done[cut:, None] - scaled[cut:]
    return dict(mean_ms=t.mean(), p99_ms=np.percentile(t, 99),
                completed_qps=t.size * 1000 / (done[-1] - scaled[cut-1,-1]))


def capacity(input_by_seed, base_rate=BASE_RATE, lo=400, hi=960):
    # Find the upper crossing. Group formation makes response time increase at very low rates.
    def evaluate(rate):
        return [point(a, t, rate, base_rate) for a,t in input_by_seed]
    def worst(rate):
        return max(r["mean_ms"] for r in evaluate(rate))
    if worst(lo) > 10:
        # The waiting time is a maximum of affine functions of inverse rate
        # (FCFS). So is the worst of the two mean response times. Locate the
        # minimum in inverse-rate space when even the light-load endpoint
        # misses its SLA because it takes too long to form a batch.
        left, right = 1/hi, 1/lo
        for _ in range(35):
            x = (2*left+right)/3
            y = (left+2*right)/3
            if worst(1/x) < worst(1/y):
                right=y
            else:
                left=x
        best_rate = 2/(left+right)
        best_mean = worst(best_rate)
        if best_mean > 10:
            return dict(offered_lower=float("nan"), offered_upper=float("nan"),
                        completed_qps=float("nan"), worst_seed_mean_ms=best_mean)
        lo = best_rate
    assert max(r["mean_ms"] for r in evaluate(hi)) > 10
    while hi-lo > .005:
        mid = (hi+lo) / 2
        if max(r["mean_ms"] for r in evaluate(mid)) <= 10:
            lo = mid
        else:
            hi = mid
    points = evaluate(lo)
    return dict(offered_lower=lo, offered_upper=hi,
                completed_qps=np.mean([r["completed_qps"] for r in points]),
                worst_seed_mean_ms=max(r["mean_ms"] for r in points))


def residual_senses():
    q = np.load("build/laion-ivf/strict256/30m.p480.k512.short.npy")[256:].reshape(-1, 4, 512)
    curves = []
    for row in q:
        pages = np.unique(row[row >= 6_500_000] // 8) + 7_500_000
        _, counts = np.unique(pages % 20000, return_counts=True)
        costs = np.array([np.maximum(counts-depth, 0).sum() for depth in range(counts.max()+1)])
        curves.append(costs)
    return curves


def upper_bound():
    curves = residual_senses()
    baseline, level_only, perfect = [], [], []
    group_count = met_depth = extra_budget = 0
    depth_sum, budget_sum, cost_to_one_sum = 0, 0, 0
    for seed in SEEDS:
        path = ARCHIVE/f"pair.b4.r750.s{seed}.8s.npz"
        with np.load(path) as f:
            arrays = {key:f[key] for key in ("rows","arrival_ms","delta_service_ms","delta_done_ms",
                                             "delta_drain_ms","delta_cold_stall_ms","delta_hint_count")}
        r = arrays["rows"]
        a = arrays["arrival_ms"]
        svc = arrays["delta_service_ms"]
        np.testing.assert_allclose(arrays["delta_done_ms"], arrays["delta_drain_ms"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(latencies(a, svc), arrays["delta_done_ms"], atol=1e-6, rtol=0)
        budgets = arrays["delta_hint_count"]
        levels = np.array([np.flatnonzero(curves[row] <= b)[0] for row,b in zip(r, budgets, strict=True)])
        residual_ms = levels * .020
        assert np.all(arrays["delta_cold_stall_ms"] >= residual_ms - 1.e-6)
        work = svc - arrays["delta_cold_stall_ms"]
        baseline.append((a, svc))
        level_only.append((a, work + residual_ms))
        perfect.append((a, work))
        cut = len(r)//5
        group_count += len(r)-cut
        met_depth += np.sum(levels[cut:] <= 1)
        depth_sum += levels[cut:].sum()
        budget_sum += budgets[cut:].sum()
        cost_to_one_sum += sum(curves[row][1] for row in r[cut:])
        extra_budget += sum(max(0,b-curves[row][0]) for row,b in zip(r[cut:],budgets[cut:],strict=True))
    points = dict(incremental=capacity(baseline), best_depth_no_link=capacity(level_only),
                  no_cold_wait_no_budget=capacity(perfect))
    stats = dict(n=int(group_count), mean_pages_budget=float(budget_sum/group_count),
                 mean_min_reads_to_depth_one=cost_to_one_sum/group_count,
                 possible_depth_le_one=int(met_depth), mean_min_residual_senses=depth_sum/group_count,
                 forced_unused_reads_per_batch=float(extra_budget/group_count))
    return dict(assumptions="Two archived 750/s traces, same interarrival draws scaled; service frozen, W=1 drained; optimistic depth bound ignores channel serialization and policy costs.",
                measured_budget=stats, capacity=points)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    summary = upper_bound()
    (OUT/"capacity_upper_bound.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
