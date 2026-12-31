"""Minimal page sets witnessing a one-round bank-depth reduction on the frozen workload."""
import csv
import json
from pathlib import Path
import numpy as np

OUT=Path("build/bank30/oracle")
TRACE=Path("build/bank30/kernel/trace.npz")
ARCHIVE=Path("build/delta30/epilogue")


def depth(pages):
    return np.unique(pages%20_000,return_counts=True)[1].max(initial=0)


def main():
    short=np.load("build/laion-ivf/strict256/30m.p480.k512.short.npy")[256:].reshape(256,4,512)
    arms=("delta","score","bank")
    states={a:[] for a in arms}
    witnesses=[]
    with np.load(TRACE) as f:
        trace={k:f[k] for a in arms for k in (a+"_page_offsets",a+"_page_ids")}
        for i, ids in enumerate(short):
            pages=np.unique(ids[ids>=6_500_000]//8)+7_500_000
            banks, sizes=np.unique(pages%20_000,return_counts=True)
            d=sizes.max()
            critical=banks[sizes==d]
            chosen=[]
            budget=int(np.diff(trace["delta_page_offsets"])[i])
            for b in critical:
                group=pages[pages%20_000==b]
                chosen.append(group[-1])
                witnesses.append((i,4*i,b,int(b)%16,d,len(critical),budget,group[-1]," ".join(map(str,group))))
            assert depth(np.setdiff1d(pages,chosen))==d-1
            for a in arms:
                x,y=trace[a+"_page_offsets"][i:i+2]
                prefetched=trace[a+"_page_ids"][x:y]
                states[a].append(depth(np.setdiff1d(pages,prefetched)))
    with (OUT/"one_round_pages.csv").open("w",newline="") as dest:
        w=csv.writer(dest)
        w.writerow(["microbatch","first_eval_query_index","bank","channel","initial_senses","min_pages_to_save_one_round","budget","page_to_prefetch","all_demand_pages_on_bank"])
        w.writerows(witnesses)
    rows=[]
    for seed in (12933,84519):
        with np.load(ARCHIVE/f"pair.b4.r750.s{seed}.8s.npz") as f:
            groups=f["rows"]
            rows.extend(groups[len(groups)//5:])
    records={}
    d0=np.array(states["delta"])[rows]
    for a in arms:
        change=d0-np.array(states[a])[rows]
        records[a]=dict(smaller=int((change>0).sum()),equal=int((change==0).sum()),
                        greater=int((change<0).sum()),groups=int(len(change)))
    (OUT/"depth_vs_incremental.json").write_text(json.dumps(records,indent=2)+"\n")
    print(records)


if __name__=="__main__":
    main()
