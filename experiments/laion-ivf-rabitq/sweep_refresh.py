"""Run paired, open-loop refresh replays and pool per-query latency histograms."""
import argparse
import csv
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

fields = "rate seed arrivals refreshes staged senses p50_ms p99_ms p999_ms pass10 output_qps".split()
main_rates = [5000, 8000, 10000, 12000, 14000, 16000, 18000, 20000, 22000, 24000, 26000,
              28000, 30000, 32000, 34000, 36000, 38000, 39000, 40000, 41000, 42000, 43000, 44000]
arms = [("stripe", 0, 0, 0), ("pca", 0, 0, 0), ("stripe", 1000000, 52.6, 0),
        ("pca", 1000000, 52.6, 0), ("pca", 1000000, 52.6, 1)]
sensitivity = [(layout, threshold, ms, aware) for threshold, ms in
               [(1000000, 10), (100000, 52.6)] for layout, aware in [("stripe", 0), ("pca", 1)]]


def run(out, arm, seed, groups, rates):
    layout, threshold, ms, aware = arm
    name = f"{layout}-x{threshold}-f{ms}-a{aware}"
    prefix = out / f"{name}-s{seed}"
    cmd = [out.parent / "refresh_open", out.parent, layout, str(threshold), str(ms), str(aware),
           str(seed), str(groups), ",".join(map(str, rates)), str(prefix) + ".bins"]
    data = subprocess.check_output(cmd, text=True)
    (Path(str(prefix) + ".csv")).write_text(",".join(fields) + "\n" + data)
    return name, seed, rates, data, cmd[-1]


def quantile(h, q):
    i = int(np.searchsorted(h.cumsum(), math.ceil(q * h.sum())))
    return (i + 1) / 100 if i < 10000 else 100 * np.exp((i - 9999) / 200)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=["main", "sensitivity", "cold", "fine", "fifo"])
    p.add_argument("--rates", type=int, nargs="+")
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--groups", type=int, default=131072)
    p.add_argument("--label", help="subdirectory for an additional grid")
    p.add_argument("--threshold", type=int, help="override the nonzero read-disturb threshold")
    p.add_argument("--duration-ms", type=float, help="override nonzero die rewrite duration")
    args = p.parse_args()
    out = args.out / (args.label or args.mode)
    out.mkdir(exist_ok=True)
    configs = sensitivity if args.mode == "sensitivity" else arms
    if args.mode == "fifo":
        configs = [("pca", 1000000, 52.6, 2)]
    if args.threshold is not None or args.duration_ms is not None:
        configs = list(dict.fromkeys(
            (layout, (args.threshold or threshold) if threshold else 0,
             (args.duration_ms or ms) if threshold else 0, aware)
            for layout, threshold, ms, aware in configs))
    rates = args.rates or main_rates
    seeds = [0] if args.mode == "cold" else list(range(1, args.seeds + 1))
    tasks = [(out, arm, seed, args.groups, rates) for arm in configs for seed in seeds]
    summary = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name, seed, rates, data, file in pool.map(lambda a: run(*a), tasks):
            hist = np.fromfile(file, dtype="<u4").reshape(len(rates), 14000)
            for i, r in enumerate(csv.DictReader(data.splitlines(), fieldnames=fields)):
                key = name, int(r["rate"])
                if key not in summary:
                    summary[key] = (np.zeros(14000, dtype="u8"), [])
                h, rows = summary[key]
                assert hist[i].sum() == (args.groups - args.groups // 50) * 32
                h += hist[i]
                rows.append(r)
            print(name, seed, "done", flush=True)
    rows = []
    for (name, rate), (h, trials) in summary.items():
        p99s = [float(r["p99_ms"]) for r in trials]
        rows.append(dict(arm=name, qps=rate, observations=h.sum(), p50_ms=quantile(h, .5),
                         p99_ms=quantile(h, .99), p999_ms=quantile(h, .999),
                         seed_p99_min=min(p99s), seed_p99_max=max(p99s),
                         pass10=np.mean([float(r["pass10"]) for r in trials]),
                         output_qps=np.mean([float(r["output_qps"]) for r in trials]),
                         refreshes=sum(int(r["refreshes"]) for r in trials),
                         staged=sum(int(r["staged"]) for r in trials)))
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

if __name__ == "__main__":
    main()
