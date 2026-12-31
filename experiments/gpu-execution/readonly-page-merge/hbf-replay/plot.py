"""Render the paired batch results produced by sweep.py."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--worst", action="store_true", help="plot the least favorable batch at each point")
    args = parser.parse_args()
    path = args.path
    with path.open() as f:
        rows = list(csv.DictReader(f))
    qds = sorted({int(r["qd"]) for r in rows})
    senses = sorted({float(r["sense_us"]) for r in rows})
    lookup = {(float(r["sense_us"]),int(r["qd"])):r for r in rows}
    pct = np.array([[float(lookup[s,q]["paired_pct"]) for q in qds] for s in senses])
    fig, ax = plt.subplots(figsize=(8,3.9), layout="constrained")
    values = np.array([[float(lookup[s,q]["min_net_us"]) for q in qds] for s in senses]) if args.worst else pct
    if values.min() < 0 < values.max():
        heat = ax.imshow(values, cmap="RdBu", norm=TwoSlopeNorm(0), aspect="auto")
    else:
        heat = ax.imshow(values, cmap="Blues", vmin=0, vmax=max(1,values.max()), aspect="auto")
    for i,s in enumerate(senses):
        for j,q in enumerate(qds):
            net = float(lookup[s,q]["paired_net_us"])
            r,g,b,_ = heat.cmap(heat.norm(values[i,j]))
            color = "black" if 0.299*r+0.587*g+0.114*b > .55 else "white"
            label = f"{values[i,j]:+.1f} µs" if args.worst else f"{pct[i,j]:+.1f}%\n{net:+.1f} µs"
            ax.text(j,i,label,ha="center",va="center",color=color)
    ax.set_xticks(range(len(qds)),qds)
    ax.set_yticks(range(len(senses)),[f"{s:g}" for s in senses])
    ax.set_xlabel("Maximum outstanding 4 KiB page reads")
    ax.set_ylabel("NAND sense time (µs)")
    ax.set_title("Smallest saving across the eight BIGANN batches" if args.worst else
                 "Net batch latency saved by cross-query page grouping",loc="left",weight="bold")
    fig.colorbar(heat,ax=ax,label="Worst batch saving (µs)" if args.worst else "Paired median saving (%)")
    fig.savefig(path.with_name("worst-batch.png" if args.worst else "latency.png"), dpi=180)


if __name__ == "__main__":
    main()
