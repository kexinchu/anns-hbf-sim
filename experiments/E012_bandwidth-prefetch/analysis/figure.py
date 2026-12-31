"""Plot distinct denominators and the W2 latency tradeoff in the E012 model."""
import csv
from pathlib import Path
import sys
import numpy as np
sys.path.append("build/tier-frontier/plot-lib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

exp=Path("experiments/E012_bandwidth-prefetch")
with (exp/"analysis/headline.csv").open() as f:
    rows={(int(r["qd"]),int(r["window"])):r for r in csv.DictReader(f) if r["order"]=="ascending"}
with (exp/"analysis/oracle.csv").open() as f:
    saturate={(int(r["qd"]),r["order"]):r for r in csv.DictReader(f)}
teal,slate,amber,muted="#00796e","#354a6c","#c06d30","#51647f"
fig,(a,b,c)=plt.subplots(1,3,figsize=(13,4.85),gridspec_kw={"width_ratios":[1.3,1,1]})
fig.text(.055,.942,"Where the bandwidth goes",fontsize=18,weight="bold",color="#1c3049")
fig.text(.055,.882,"Single-copy SPANN   /   LAION 30M   /   4 queries per batch   /   fixed Recall@10 of 95.068%",fontsize=11,color=muted)
r=rows[20000,2]
barlabels=["Link ceiling","Oracle, bank order","Oracle, ascending","HBF busy","End to end","Useful end to end"]
bw=[3072,float(saturate[(20000,"bank")]["physical_GBs"]),float(saturate[(20000,"ascending")]["physical_GBs"]),
    float(r["hbf_busy_GBs"]),float(r["e2e_GBs"]),float(r["e2e_useful_GBs"])]
a.set_title("Bandwidth at QD 20,000  ·  GB/s",loc="left",fontsize=11.5,pad=12)
a.barh(np.arange(6),bw,color=["#c4cedd",amber,amber,slate,teal,teal],height=.42)
for j,(name,v) in enumerate(zip(barlabels,bw)):
    a.text(0,j-.27,name,color="#213e55",fontsize=9.3,va="bottom")
    a.text(v+55,j,f"{v:,.0f}",va="center",fontsize=9.4,weight="bold")
a.set_ylim(5.47,-.78)
a.set_xlim(0,3650)
a.set_yticks([])
a.set_xticks([0,1000,2000,3000])
a.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
a.spines["left"].set_visible(False)
a.grid(axis="x",alpha=.16)
qds=[512,4096,20000]
for ax,key,title,lim in [(b,"qps","Throughput  ·  QPS",2850),(c,"p99_ms","Batch P99  ·  ms",15)]:
    for j,(w,color) in enumerate([(1,slate),(2,teal),(4,"#91beb4")]):
        vals=[float(rows[(q,w)][key]) for q in qds]
        xx=np.arange(3)+(j-1)*.25
        ax.bar(xx,vals,width=.225,color=color,label=f"W{w}")
    ax.set_title(title,loc="left",fontsize=11.5,pad=12)
    ax.set_ylim(0,lim)
    ax.set_xticks(range(3),["512","4,096","20,000"])
    ax.set_xlabel("Global QD")
    ax.grid(axis="y",alpha=.2)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
b.legend(ncol=3,loc="upper left",bbox_to_anchor=(0,.996),frameon=False,fontsize=9,borderaxespad=0,columnspacing=1,handlelength=1.15)
for ax in a,b,c:
    ax.spines[["top","right"]].set_visible(False)
    ax.spines["bottom"].set_color("#d2d9e0")
    ax.tick_params(length=0,pad=5,labelsize=9,colors="#51647f")
    ax.set_axisbelow(True)
fig.subplots_adjust(left=.055,bottom=.22,right=.986,top=.741,wspace=.24)
fig.text(.055,.072,"W = admitted batches. W2 and W4 include 10 µs per batch. Busy and end-to-end rates use W2. Oracle assumes all addresses are ready.",fontsize=9.15,color=muted)
fig.text(.055,.029,"Measured GPU stages + archived routing + simulated HBF. Excludes real command delivery and DMA. P99 includes waiting inside the window.",fontsize=9.15,color=muted)
fig.savefig(exp/"figures/replay-001.png",dpi=155,bbox_inches="tight")
