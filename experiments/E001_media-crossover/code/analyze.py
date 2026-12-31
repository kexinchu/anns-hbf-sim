"""Aggregate simulated per-barrier times, recompute crossings and render the sensitivity curves."""
from pathlib import Path
import csv
import json
import os
import sys
import tempfile

import numpy as np

EXP = Path("experiments/E001_media-crossover")
CFG = json.loads((EXP / "configs/grid.json").read_text())
BATCH = CFG["batch"]
BATCHES = CFG["queries"] // BATCH
DEFAULT = CFG["default_qd"], CFG["default_gbs"]
NAMES = ["ivf350", "ivf350-repeat", "spann35", "spann40", "spann34-solo", "spann34-file"]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)


def summarize(raw):
    metrics, timings = {}, {}
    for name in NAMES:
        with np.load(raw / f"{name}.npz") as data:
            waits = data["wait_ms"].sum(2)
            gpu = data["gpu_control_ms"]
            pages = data["pages"].sum(1)
            grid = data["grid"]
            hits = data["hits"]
            repeats = len(gpu) // BATCHES
            np.testing.assert_array_equal(data["grid"][0], DEFAULT)
            np.testing.assert_allclose(data["wait_ms"][0], data["nominal_ms"], rtol=0, atol=1e-10)
        for (qd, rate), delay in zip(grid, waits):
            duration = gpu + delay
            per_pass = BATCH * 1000 / duration.reshape(repeats, BATCHES).mean(1)
            key = name, int(qd), int(rate)
            timings[key] = duration.reshape(repeats, BATCHES).mean(0)
            metrics[key] = dict(method=name, qd=int(qd), link_gbs=int(rate), repeats=repeats,
                recall=hits.mean(), qps=BATCH * 1000 / duration.mean(), pass1_qps=per_pass[0],
                pass2_qps=per_pass[1] if repeats == 2 else "", gpu_control_ms=gpu.mean(),
                wait_ms=delay.mean(), mean_ms=duration.mean(), p99_ms=np.percentile(duration, 99),
                pages_q=pages.mean()/BATCH, physical_gbs=pages.sum()*4096/(1e6*duration.sum()),
                media_active_gbs=pages.sum()*4096/(1e6*delay.sum()))
    return metrics, timings


def compare(metrics, timings):
    rng = np.random.default_rng(3451)
    weights = rng.multinomial(BATCHES, np.full(BATCHES, 1 / BATCHES), size=2000) / BATCHES
    comparisons, transitions = [], []
    for base in NAMES[:2]:
        for tested in NAMES[2:]:
            for axis in ("qd", "aggregate_gbs"):
                prev = None
                for value in CFG[axis]:
                    point = (value, DEFAULT[1]) if axis == "qd" else (DEFAULT[0], value)
                    a, b = (base, *point), (tested, *point)
                    diff = timings[a] - timings[b]
                    lower, upper = np.percentile(weights @ diff, [2.5, 97.5])
                    ratio = metrics[b]["qps"] / metrics[a]["qps"]
                    assert np.isclose(diff.mean(), metrics[a]["mean_ms"] - metrics[b]["mean_ms"])
                    comparisons.append(dict(base=base, compared=tested, axis=axis, value=value,
                        spann_over_ivf=ratio, ivf_minus_spann_ms=diff.mean(), boot025_ms=lower,
                        boot975_ms=upper, positive_batch_fraction=(diff > 0).mean()))
                    if prev and (prev[1] > 1) != (ratio > 1):
                        transitions.append(dict(base=base, compared=tested, axis=axis, low=prev[0],
                            high=value, low_ratio=prev[1], high_ratio=ratio))
                    prev = (value, ratio)
    return comparisons, transitions


def plot(metrics, cross, target):
    sys.path.append("build/tier-frontier/plot-lib")
    with tempfile.TemporaryDirectory(dir=target.parent) as mpldir:
        os.environ["MPLCONFIGDIR"] = mpldir
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
        fig, axes = plt.subplots(1, 2, figsize=(11.1, 4.6), sharey=True)
        for ax, axis in zip(axes, ("qd", "aggregate_gbs")):
            q_axis = axis == "qd"
            vals = CFG[axis]
            for method, desc, color, style in [
                    ("ivf350", "IVF–RaBitQ Top-256", "#283f67", "-"),
                    ("spann35", "SPANN 35 lists", "#bd520a", "-"),
                    ("spann40", "SPANN 40 lists", "#007c73", "--")]:
                rows = [metrics[method, x, DEFAULT[1]] if q_axis else metrics[method, DEFAULT[0], x]
                        for x in vals]
                ax.plot(vals, [r["qps"] for r in rows], style, lw=1.8, label=desc, color=color,
                        marker="o", ms=2.7)
                lo, hi = np.sort([[r["pass1_qps"], r["pass2_qps"]] for r in rows], axis=1).T
                ax.fill_between(vals, lo, hi, color=color, alpha=.1)
            p = next(r for r in cross if r["base"] == "ivf350" and r["compared"] == "spann35" and r["axis"] == axis)
            ax.axvspan(p["low"], p["high"], color="#504a5e", alpha=.24)
            center = (p["low"] * p["high"])**.5
            ax.annotate(f'{p["low"]}–{p["high"]}', xy=(center, 1000), xytext=(center * .635, 1730),
                        arrowprops={"arrowstyle": "->", "color": "#494f59"}, ha="center")
            ax.set_xscale("log")
            marks = [64, 128, 256, 512, 1024, 4096, 20000] if q_axis else [16,32,64,128,256,512,1024,3072]
            ax.xaxis.set_major_locator(FixedLocator(marks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda n, i: f"{n:,.0f}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel("Outstanding page limit (QD)" if q_axis else "Aggregate return link (GB/s)")
            ax.set_title("Link fixed at 3,072 GB/s" if q_axis else "QD fixed at 20,000", fontsize=11)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.2)
            ax.tick_params(labelsize=9)
        axes[0].set_ylabel("Modeled queries per second")
        axes[0].set_ylim(0, 2620)
        fig.suptitle("LAION 30M  ·  4 queries in flight  ·  20 µs sense  ·  Recall@10 ≥ 95%", fontsize=13)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0,.080,1,.962))
        fig.savefig(target, dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    run = sys.argv[1]
    data, timing = summarize(EXP / "results" / run / "raw")
    paired, crossings = compare(data, timing)
    dest = EXP / "analysis"
    write_csv(dest / f"{run}-metrics.csv", list(data.values()))
    write_csv(dest / f"{run}-paired.csv", paired)
    write_csv(dest / f"{run}-crossings.csv", crossings)
    plot(data, crossings, EXP / "figures" / f"{run}.png")
    print("Grid points:", len(data), "comparisons:", len(paired), "intervals:", len(crossings))
