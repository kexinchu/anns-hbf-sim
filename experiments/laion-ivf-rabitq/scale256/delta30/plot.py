"""Plot measured arrival-rate sweeps and the paired break-even comparison."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path("build/delta30/online")


def rows(folder, name):
    with (folder / name).open() as source:
        return list(csv.DictReader(source))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT)
    folder = p.parse_args().folder
    points = rows(folder, "throughput.csv")
    costs = rows(folder, "paired_costs.csv")
    colors = {"native": "#364f6b", "delta": "#ac4f22"}
    labels = {"native": "Native scan", "delta": "Cold-page publication"}
    fig, (latency, cost) = plt.subplots(1, 2, figsize=(8.8, 3.65), layout="constrained")
    normal_max = max([10.] + [float(r["worst_seed_mean_ms"]) for r in points if float(r["worst_seed_mean_ms"]) < 30])
    overflow = {}
    for arm in colors:
        arm_points = sorted((r for r in points if r["arm"] == arm), key=lambda r: int(r["offered_qps"]))
        x = [int(r["offered_qps"]) for r in arm_points]
        y = [float(r["worst_seed_mean_ms"]) for r in arm_points]
        latency.plot(x, [delay if delay < 30 else np.nan for delay in y], color=colors[arm], label=labels[arm])
        for rate, delay, row in zip(x, y, arm_points, strict=True):
            if delay >= 30:
                overflow.setdefault(rate, []).append(delay)
                continue
            latency.scatter(rate, delay, marker="o", color=colors[arm],
                            facecolors=colors[arm] if row["passed_both"] == "True" else "white")
    for rate, delays in overflow.items():
        y = normal_max + .25
        latency.scatter(rate, y, marker="^", color=".25")
        latency.annotate(f"{rate} QPS, {min(delays)/1000:.2f}–{max(delays)/1000:.2f} s",
                         (rate, y), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=8)
        latency.set_ylim(top=normal_max+1)
    latency.axhline(10, linestyle="--", lw=1, color=".4")
    latency.set(xlabel="Offered queries/s", ylabel="Worst-seed mean latency (ms)")
    latency.legend(loc="best", frameon=False, fontsize=8)
    same_kernel = folder.resolve() == (ROOT.parent/"epilogue").resolve()
    comparisons = [("HBF wait saved", "hbf_saved_us", "#267b71")]
    if not same_kernel:
        comparisons.append(("Change in scan + page planning", "publish_path_us", "#965330"))
    for label, key, color in comparisons:
        metric = sorted((r for r in costs if r["metric"] == key), key=lambda r: int(r["offered_qps"]))
        x = [int(r["offered_qps"]) for r in metric]
        cost.plot(x, [float(r["mean"]) for r in metric], "o-", color=color, label=label)
        cost.fill_between(x, [float(r["bootstrap_low"]) for r in metric],
                          [float(r["bootstrap_high"]) for r in metric], color=color, alpha=.17)
    if same_kernel:
        control = json.loads((ROOT.parent/"kernel"/"gate_control.json").read_text())["publish_minus_empty"]
        cost.axhspan(*control["row_bootstrap_95_us"], alpha=.13, color="#965330")
        cost.axhline(control["gpu_mean_us"], color="#965330", linestyle="--", label="GPU publication cost (same binary)")
        cost.set_ylim(bottom=0)
    else:
        cost.axhline(0, lw=.8, color=".5")
    cost.set(xlabel="Offered queries/s", ylabel="Time per batch of four (µs)")
    cost.legend(loc="best", frameon=False, fontsize=8)
    for ax in (latency, cost):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    fig.savefig(folder / "paired.png", dpi=175)


if __name__ == "__main__":
    main()
