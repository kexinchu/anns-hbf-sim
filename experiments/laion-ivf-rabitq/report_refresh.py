"""Plot the open-arrival sweep and resample paired phase/arrival seeds for SLO rates."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

labels = {"stripe-x0-f0-a0": "No refresh, striped", "stripe-x1000000-f52.6-a0": "Ordinary, striped",
          "pca-x1000000-f52.6-a0": "Ordinary, centroid partition",
          "pca-x1000000-f52.6-a1": "Candidate-aware, centroid partition"}
short = {"stripe-x0-f0-a0": labels["stripe-x0-f0-a0"],
         "stripe-x1000000-f10-a0": "Ordinary, striped",
         "pca-x1000000-f10-a1": "Candidate-aware, centroid partition"}


def report(out):
    def rows(folder):
        with (out/folder/"summary.csv").open() as f:
            return list(csv.DictReader(f))
    data = rows("main")
    short_data = rows("sensitivity") + [r for r in data if r["arm"]=="stripe-x0-f0-a0"]
    colors = ["#36404c", "#af4e23", "#88619a", "#06796e"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, constrained_layout=True)
    for ax, points, names, title in zip(axes, (data, short_data), (labels, short),
                                        ("52.6 ms continuous die occupation", "10 ms continuous die occupation")):
        for (arm, name), color in zip(names.items(), colors if names is labels else [colors[i] for i in (0,1,3)]):
            curve = sorted((int(r["qps"])/1000,float(r["p99_ms"])) for r in points if r["arm"]==arm and int(r["qps"])<=43000)
            x,y = zip(*curve)
            ax.plot(x, y, marker="o", color=color, markersize=3, label=name, lw=1.5,
                    linestyle="--" if arm in ("pca-x1000000-f52.6-a1","pca-x1000000-f10-a1") else "-")
        ax.set_title(title)
        ax.set_xlabel("Offered load (thousand queries/s)")
        ax.set_yscale("log")
        ax.axhline(10, lw=.8, color="#666", ls=":")
        ax.grid(axis="y",alpha=.2)
        ax.legend(fontsize=8,loc="upper left")
    axes[0].set_ylabel("End-to-end P99 (ms, log scale)")
    fig.savefig(out/"p99-load.png", dpi=180)
    fig.savefig(out/"p99-load.pdf")
    rng=np.random.default_rng(147)
    weights = rng.multinomial(8,[1/8]*8,size=5000)/8
    table=[]
    intervals={}
    for arm in list(labels)+["pca-x1000000-f52.6-a2","stripe-x1000000-f10-a0","pca-x1000000-f10-a1"]:
        values={}
        for folder in ("main","fine","fifo","sensitivity","short-fine"):
            for seed in range(1,9):
                path=out/folder/f"{arm}-s{seed}.csv"
                if not path.exists():
                    continue
                with path.open() as f:
                    for r in csv.DictReader(f):
                        values.setdefault(int(r["rate"]),np.full(8,np.nan))[seed-1]=float(r["pass10"])
        rates=np.array(sorted(values))
        a=np.stack([values[k] for k in rates])
        assert np.isfinite(a).all()
        valid=a.mean(axis=1)>=.99
        point=np.max(rates[valid])
        samples=np.where((weights@a.T)>=.99,rates,0).max(axis=1)
        intervals[arm]=samples
        table.append(dict(arm=arm,max_passing_qps=point,next_failing_qps=min(rates[(rates>point)&~valid]),
                          bootstrap_grid_low=np.percentile(samples,2.5),bootstrap_grid_high=np.percentile(samples,97.5)))
    with (out/"slo.csv").open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=table[0])
        w.writeheader()
        w.writerows(table)
    for compare in ("stripe-x1000000-f52.6-a0","pca-x1000000-f52.6-a0"):
        delta=intervals["pca-x1000000-f52.6-a1"]-intervals[compare]
        print(compare,"paired grid delta 95%",np.percentile(delta,[2.5,97.5]))

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    report(p.parse_args().out)
