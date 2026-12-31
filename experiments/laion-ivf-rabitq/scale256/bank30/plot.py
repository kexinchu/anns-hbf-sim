"""Physical cold demand latency and dead reads at equal issue counts."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("build/bank30/results/paired")


def main():
    with (OUT/"policy_comparison.csv").open() as f:
        rows={r["arm"]:r for r in csv.DictReader(f)}
    diagnostic=json.loads(Path("build/bank30/oracle/trace.visible.json").read_text())["row_weighted_at_750"]
    entries=[]
    for key,label in (("incremental","Incremental"),("score","Score only"),("bank","Online bank-aware"),
                      ("visible","Visible-pool oracle"),("oracle_exact","All-demand oracle")):
        if key=="visible":
            cost=diagnostic["mean_us"]["equal_physical_ticks"]
            waste=diagnostic["mean_pages_per_query"]["equal_waste"]
        else:
            cost=float(rows[key]["cold_gate_us"]);waste=float(rows[key]["wasted_per_query"])
        entries.append((label,cost,waste))
    colors=["#566879","#89a2bd","#187775","#bc8641","#774c14"]
    fig,(a,b)=plt.subplots(1,2,sharey=True,figsize=(9.8,3.15),layout="constrained")
    for ax,idx,axis in [(a,1,"Exposed cold-page wait (µs / batch)"),(b,2,"Unused prefetch pages / query")]:
        data=[r[idx] for r in entries]
        bars=ax.barh(range(len(data)),data,color=colors,height=.58)
        ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=9)
        ax.set_xlim(0,max(data)*1.16)
        ax.set_xlabel(axis)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x",alpha=.2)
    a.set_yticks(range(len(entries)),labels=[r[0] for r in entries])
    a.invert_yaxis()
    fig.savefig(OUT/"physical_comparison.png",dpi=165)


if __name__=="__main__":
    main()
