"""Draw the capacity, throughput and concurrency tradeoff from verified E009 records."""
import csv
import sys
from pathlib import Path
import numpy as np
sys.path.append("build/tier-frontier/plot-lib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d=Path(__file__).resolve().parents[1]
raw=d/"results/paired-001/raw"
table=list(csv.DictReader((d/"analysis/service.csv").open()))
aligned=np.load(raw/"aligned.npz")
layout=np.load("experiments/E004_single-copy-layout/results/layout-001/raw/layout.npz")
replica=aligned["offsets"][-1]*4096/2**30
single=layout["payload_bytes"][3]/2**30
colors=["#374867","#007d70"]
fig,(ax,bx,cx)=plt.subplots(1,3,figsize=(12,4.15),gridspec_kw={"width_ratios":[.81,1.15,1.24]})
fig.suptitle("LAION 30M    /    Same ordered Top-10    /    Recall@10  95.068%",fontsize=15,y=.99)
ax.set_title("HBF payload (GiB)",loc="left",pad=11,fontsize=12)
ax.set_ylim(0,91)
ax.bar([0,1],[replica,single],color=colors,width=.59)
for i,v in enumerate([replica,single]):
    ax.text(i,v+2.3,f"{v:.2f}",ha="center",fontsize=11)
ax.set_xticks([0,1],["Replicated","Single"])
ax.set_xlabel("Physical layout")
x=np.arange(3)
for k,key in enumerate(["replica_qps","tuple_qps"]):
    y=[float(a[key]) for a in table]
    loc=x+(k-.5)*.38
    bx.bar(loc,y,width=.365,color=colors[k])
    for j,v in enumerate(y):
        bx.text(loc[j],v+55,f"{v:.0f}",ha="center",fontsize=8.5)
bx.set_title("Queries per second",loc="left",pad=11,fontsize=12)
bx.set_ylim(0,2700)
y,lo,hi=[np.array([float(row[key])*100 for row in table]) for key in ("retained","lo","hi")]
cx.axhline(90,color="#b05c2e",ls="--",lw=1.5)
cx.text(-.1,90.7,"90% target",color="#9b4a25",fontsize=9)
cx.errorbar(x,y,yerr=[y-lo,hi-y],capsize=5,color=colors[1],marker="o",ms=6,lw=2)
cx.set_title("Single-copy QPS retained",loc="left",pad=11,fontsize=12)
cx.set_ylim(70,100)
cx.set_xlim(-.25,2.33)
cx.set_yticks([70,80,90,100],["70%","80%","90%","100%"])
for j,v in enumerate(y):
    cx.text(j,(v-3.6 if j==0 else v+1.85),f"{v:.2f}%",ha="center",fontsize=10)
for axis in [ax,bx,cx]:
    if axis!=ax:
        axis.set_xticks(x,[f"{int(r['qd']):,}" for r in table])
        axis.set_xlabel("Outstanding 4 KiB pages (QD)")
    axis.spines[["top","right"]].set_visible(False)
    axis.grid(axis="y",alpha=.2)
    axis.set_axisbelow(True)
fig.subplots_adjust(top=.79,left=.046,right=.985,bottom=.254,wspace=.29)
fig.text(.045,.048,"4 queries, one batch in flight. Measured GPU stages + archived routing + HBF simulation. Error bars show paired 95% intervals.",fontsize=9.5,color="#445570")
fig.savefig(d/"figures/paired-001.png",dpi=155,bbox_inches="tight")
