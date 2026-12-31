"""Combine common-workload measurements, validate units and draw recall/QPS frontiers."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np

ROOT = Path("build/tier-frontier")
OUT = Path(__file__).resolve().parent / "figure"
IVF = "IVF–RaBitQ / fixed 256"
SHORT = "IVF–RaBitQ / fixed 96"
FUSION = "FusionANNS stopping / IVF–RaBitQ"
RUMMY = "RUMMY-style shared lists"
SPANN = "SPANN / GPU head graph"
BANG = "BANG-Base / Vamana"
ORDER = [BANG, SPANN, RUMMY, FUSION, IVF, SHORT]
COLORS = ["#006aa7", "#a14714", "#00845f", "#7b43a1", "#272c40", "#8a7373"]
MARKERS = ["o", "s", "^", "D", "v", "x"]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def row(size, method, knob, recall, qps, pages, wait, sw, mean, p99, query_count, batch):
    size, q, b = int(size), int(query_count), int(batch)
    r, speed, pages, wait, sw, mean = map(float,(recall,qps,pages,wait,sw,mean))
    assert 0 < r <= 1 and speed > 0 and pages > 0 and wait >= 0 and sw >= 0
    assert q==1024 and b==4 and abs(speed*mean/1000-b)<0.0001, (method,mean,speed)
    assert abs(mean-wait-sw)<0.001,(method,mean,wait,sw)
    return dict(size_m=size,method=method,setting=knob,queries=q,batch=b,windows=1,
                recall_at_10=r,qps=speed,mean_batch_ms=mean,p99_batch_ms=float(p99),
                gpu_and_control_ms=sw,exposed_hbf_wait_ms=wait,pages_per_query=pages,
                hbf_traffic_GBs=pages*4096*speed/1e9)


def combine():
    rows = []
    for f in [ROOT/"ivf/ivf.csv", *sorted((ROOT/"rummy").glob("*m.p*.n1024.csv"))]:
        for d in read(f):
            if int(d["n"])!=1024 or int(d.get("duplicate_candidates",0))>0:
                continue
            name=d["method"]
            if "RUMMY" in name:
                label=RUMMY
            elif "stopping" in name:
                label=FUSION
            elif name.endswith("256"):
                label=IVF
            elif name.endswith("96"):
                label=SHORT
            else:
                raise ValueError(name)
            rows.append(row(d["size_m"], label, "nprobe="+d["nprobe"], d["recall"], d["qps"],
                            d["pages_per_query"], d["device_wait_ms"], d["gpu_sw_ms"],
                            d["mean_ms"],d["p99_ms"],d["n"],d["batch"]))
    for d in read(ROOT/"spann/graph-head/paired.csv"):
        rows.append(row(1,SPANN,d["setting"],d["recall"],d["qps"],d["pages_q"],
                        d["wait_ms"],d["gpu_ms"],d["mean_ms"],d["p99_ms"],d["queries"],d["batch"]))
    for d in read(ROOT/"graph/frontier_input.csv"):
        rows.append(row(1,BANG,d["setting"],d["recall"],d["qps"],d["pages_q"],
                        d["wait_ms"],d["gpu_ms"],d["mean_ms"],d["p99_ms"],1024,4))
    return sorted(rows,key=lambda r:(r["size_m"],ORDER.index(r["method"]),r["recall_at_10"]))


def render(rows):
    fig, axes = plt.subplots(1,2,figsize=(12.25,5.85),layout="constrained",sharey=True)
    for ax,size in zip(axes,[1,30]):
        for method,color,marker in zip(ORDER,COLORS,MARKERS):
            pts=[v for v in rows if v["method"]==method and v["size_m"]==size]
            if not pts:
                continue
            ax.plot([r["recall_at_10"]*100 for r in pts],[r["qps"] for r in pts],
                    c=color,marker=marker,ms=6,lw=1.6,
                    ls="--" if method==SHORT else "-",label=method)
        ax.set(title=f"LAION {size}M",xlabel="Recall@10 (%)",yscale="log")
        ax.grid(which="major",axis="both",alpha=.22)
        ax.grid(which="minor",axis="y",alpha=.10)
        ax.spines[["right","top"]].set_visible(False)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:,.0f}"))
    lo, hi=axes[0].get_ylim()
    ticks=[v for v in (200,300,400,600,1000,2000,3000,4000,6000,8000,10000) if lo<=v<=hi]
    axes[0].set_yticks(ticks)
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("Queries / second")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncols=3,
               frameon=False,fontsize=9)
    fig.suptitle("GPU + VRAM + modeled HBF  |  batch 4, one batch in flight",fontsize=14)
    fig.savefig(OUT/"recall-qps.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    points=combine()
    write(OUT/"recall-qps.csv",points)
    matched=[]
    for size in (1,30):
        for method in ORDER:
            for target in (.85,.90,.95,.97,.99):
                feasible=[r for r in points if r["size_m"]==size and r["method"]==method and r["recall_at_10"]>=target]
                if feasible:
                    matched.append(dict(target_recall=target, **max(feasible,key=lambda r:r["qps"])))
    write(OUT/"matched.csv",matched)
    render(points)
