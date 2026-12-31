"""Context for the same-route, tuned baseline comparison at five queue depths."""
from pathlib import Path
import sys
import csv
import numpy as np
sys.path.append("build/tier-frontier/plot-lib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((d/"analysis/hardware.csv").open()))
def series(arm,key):
    return np.asarray([float(row[key]) for row in rows if row["path"]==arm])
base,adaptive="prefix40","adaptive"
qd=series(base,"qd").astype(int)
labels=[f"{x:,}" for x in qd]
x=np.arange(len(qd))
fig,(ax,bx)=plt.subplots(1,2,figsize=(10.6,4.1))
for key,name,color,marker in [(base,"Tuned SPANN   95.000%","#344767","o"),
                               (adaptive,"Adaptive   95.215%","#008174","s")]:
    y=series(key,"conditional_qps")
    ax.plot(x,y,lw=2.2,color=color,marker=marker,ms=6,label=name)
ax.legend(frameon=False,loc="upper left",fontsize=9)
ax.set_title("Throughput at measured Recall@10",loc="left",fontsize=12,pad=12)
ax.set_ylabel("Queries per second")
ax.set_ylim(0,3600)
gain=100*(series(adaptive,"conditional_qps")/series(base,"conditional_qps")-1)
bx.bar(x,gain,width=.61,color=["#008174" if v>=5 else "#99a9bc" for v in gain])
for j,v in enumerate(gain):
    bx.text(j,v+.35,f"{v:.2f}%",ha="center",fontsize=10)
bx.axhline(5,lw=1.3,color="#a6501c",linestyle="--")
bx.text(4.3,5.35,"5% target",color="#95411a",ha="right")
bx.set_title("Adaptive QPS gain over tuned SPANN",loc="left",fontsize=12,pad=12)
bx.set_ylim(0,16)
bx.set_ylabel("Relative gain (%)")
for axis in (ax,bx):
    axis.spines[["top","right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y",alpha=.2)
    axis.set_xticks(x,labels)
    axis.set_xlabel("Outstanding 4 KiB pages (QD)")
fig.subplots_adjust(left=.08,right=.985,top=.79,bottom=.23,wspace=.23)
fig.suptitle("LAION 30M    /    Shared 64-head routing    /    GPU stages + HBF replay",fontsize=14,y=.98)
fig.text(.08,.025,"4 queries per batch, one batch in flight. GPU times held fixed. QD 64 exceeds 10 ms mean latency for both paths.",fontsize=9,color="#425169")
fig.savefig(d/"figures/tuned-001.png",dpi=160,bbox_inches="tight")
