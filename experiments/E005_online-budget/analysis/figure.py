"""Scientific plot of conditional mean throughput and batch tails at matched settings."""
import csv
from pathlib import Path
import sys
import numpy as np

sys.path.append("build/tier-frontier/plot-lib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

exp=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((exp/"analysis/hardware.csv").open()))
performance={row["path"]:row for row in csv.DictReader((exp/"analysis/performance.csv").open())}
fig,axes=plt.subplots(1,2,figsize=(11,4.4))
styles=[("prefix34","Fixed 34 of 64","#364865","o","-"),
        ("direct34","Direct 34","#af6716","^","--"),
        ("adaptive","Adaptive of 64","#007970","s","-")]
for name,label,color,symbol,style in styles:
    records=[r for r in rows if r["path"]==name]
    qd=[int(r["qd"]) for r in records]
    for k,(ax,metric,title) in enumerate(zip(axes,["conditional_qps","p99_ms"],["Queries per second","Batch P99 (ms)"])):
        suffix=f" ({float(performance[name]['recall']):.3%})"
        ax.plot(qd,[float(r[metric]) for r in records],color=color,marker=symbol,ls=style,
                linewidth=2,label=label+suffix,markersize=5)
        ax.set_xscale("log")
        ax.set_xticks(qd,[f"{v:,}" for v in qd])
        ax.set_xlabel("Outstanding page limit (QD)")
        ax.set_title(title,loc="left",fontsize=12)
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.23)
axes[0].set_ylim(0,3400)
axes[1].set_ylim(0,20)
fig.suptitle("LAION 30M    /    GPU stages + HBF replay    /    4 queries, one batch in flight",fontsize=14,y=.98)
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",frameon=False,ncols=3,
           title="Route and measured Recall@10",bbox_to_anchor=(.5,-.01))
fig.subplots_adjust(left=.07,right=.98,top=.81,bottom=.29,wspace=.22)
fig.savefig(exp/"figures/online-001.png",dpi=170,bbox_inches="tight")
