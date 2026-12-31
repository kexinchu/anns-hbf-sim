"""Address-selection diagnostic on measured causal waves. Times are ideal cold-gate waits."""
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"stream30"))
import media

OUT = Path("build/bank30/results")
PREDICTED = round(512 * (30_000_000 - 6_500_000) / 30_000_000)


def choose(observed, sent, cap, use_bank):
    # Deduplicate observations within each query, preserving the best observed score.
    q, p, s = (np.concatenate(x) for x in zip(*observed, strict=True))
    by_key = np.lexsort((s, p, q))
    q,p,s = q[by_key],p[by_key],s[by_key]
    first = np.r_[True, (np.diff(q)!=0) | (np.diff(p)!=0)]
    q,p,s = q[first],p[first],s[first]
    by_query_score = np.lexsort((p,s,q))
    q,p = q[by_query_score],p[by_query_score]
    index = np.arange(len(p))
    rank = index - np.maximum.accumulate(np.where(np.r_[True,np.diff(q)!=0],index,0))
    # A physical page may help several queries. Its strongest causal rank wins.
    by_rank = np.lexsort((p,rank))
    _, first = np.unique(p[by_rank], return_index=True)
    keep = by_rank[first]
    p,rank=p[keep],rank[keep]
    unsent = ~np.isin(p,sent)
    p,rank=p[unsent],rank[unsent]
    assert cap<=len(p)
    depth = np.zeros(len(p),dtype="i4")
    if use_bank:
        likely = np.flatnonzero(rank<PREDICTED)
        bank = p[likely]%20000
        order=np.lexsort((p[likely],rank[likely],bank))
        bank=bank[order]
        if len(bank):
            # The next page selected from this bank removes its current top
            # predicted sense layer. Reserve the last page for ordinary ranking.
            _, sizes = np.unique(bank,return_counts=True)
            start = np.repeat(np.cumsum(sizes)-sizes,sizes)
            layers = np.repeat(sizes,sizes)-(np.arange(len(bank))-start)
            depth[likely[order]] = np.maximum(0,layers-1)
    return p[np.lexsort((p,rank,-depth))[:cap]]


def main():
    path=Path("build/bank30/kernel/trace.npz")
    short=np.load("build/laion-ivf/strict256/30m.p480.k512.short.npy")[256:].reshape(-1,4,512)
    reference = [np.unique(row[row>=6500000]//8) + media.COLD for row in short]
    with np.load(path) as f:
        names=[k for k in f if any(k.startswith(x) for x in ("pool_","delta_","bank_","score_"))]
        t={k:f[k] for k in names}
        visible=f["stage_reveal_ns"]
    modes=("incremental","measured_score","measured_bank","query_rank","predicted_layers")
    misses={m:[] for m in modes}
    wasted={m:[] for m in modes}
    for i, req in enumerate(reference):
        streams={}
        for src in ("delta","pool","score","bank"):
            l,h=t[src+"_page_offsets"][i:i+2]
            streams[src]={key:t[src+"_"+key][l:h] for key in ("page_ids","group","score")}
            if src in ("delta","pool"):
                streams[src]["q"]=t[src+"_q"][l:h]
        picks={m:streams[a]["page_ids"] for m,a in zip(modes[:3],("delta","score","bank"),strict=True)}
        picks.update({m:np.array([],dtype="u4") for m in modes[3:]})
        observed=[]
        for g in np.argsort(visible[i],kind="stable"):
            for a in ("pool","delta"):
                sel=streams[a]["group"]==g
                observed.append(tuple(streams[a][k][sel] for k in ("q","page_ids","score")))
            cap=np.sum(streams["delta"]["group"]==g)
            for mode in modes[3:]:
                if not cap: continue
                cur=choose(observed,picks[mode],cap,use_bank=(mode=="predicted_layers"))
                picks[mode]=np.r_[picks[mode],cur]
        for m, chosen in picks.items():
            assert len(np.unique(chosen))==len(picks["incremental"])
            remaining=np.setdiff1d(req,chosen)
            misses[m].append([remaining.astype("i4")])
            wasted[m].append(len(chosen) - len(req) + len(remaining))
    out={}
    for m in modes:
        t=media.prepare(np.zeros((len(reference),1)),[[None] for _ in reference],misses[m])
        waited=media.isolate(t,prefetch=False)["service_ms"]*1000
        out[m]=dict(ideal_cached_selection_wait_us=waited.mean(),wasted_per_query=np.mean(wasted[m])/4)
    out["assumptions"]=f"Equal weight per distinct microbatch. Four causal releases. Prediction {PREDICTED} distinct pages/query from the known cold fraction. End-of-scan waits assuming the selected pages arrived; extra selection and capture costs omitted from this diagnostic."
    (OUT/"predicted_layers.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
