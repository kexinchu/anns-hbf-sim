"""Frozen allocation of 128 private pilots among 1,024 candidates on the SciFact packed layout."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
CACHE=ROOT/"build/anns-maxsim-discovery"
sys.path.insert(0,str(ROOT/"calibration/anns-maxsim-discovery"))
sys.path.insert(0,str(CACHE/"python-deps"))
from pilot_placement import run_arm
from paid_page_scores import ROW,PAGE
from scifact_oracle import load_data
from split_page_probe import shortlist,K,VERIFY
from threadpoolctl import threadpool_limits

WIDTH=384
BUDGET=128
N=48
SEED=20261220
ARMS=("common","private","random","centroid_gain","cutoff")
METRICS=("hits","pages","runs","dots")

def sha(f):
    with f.open("rb") as s:
        return hashlib.file_digest(s,"sha256").hexdigest()

def allocation(docs,sim,orig,private,common,qid):
    eligible=docs[private[docs]!=common[docs]]
    k=min(len(eligible),BUDGET)
    gain=np.maximum(0.0,sim[:,private[eligible]]-sim[:,common[eligible]]).sum(axis=0,dtype=np.float64)
    ranked=docs[np.lexsort((docs,-orig[docs]))]
    rank=np.full(len(common),-1,dtype=np.int32)
    rank[ranked]=np.arange(len(ranked))
    ordering={
        "random":np.random.default_rng([SEED,qid,0xD04]).permutation(len(eligible)),
        "centroid_gain":np.lexsort((eligible,-gain)),
        "cutoff":np.lexsort((eligible,np.abs(rank[eligible]-(WIDTH-.5))))}
    arms={"common":common,"private":private}
    for arm,order in ordering.items():
        picked=eligible[order[:k]]
        arms[arm]=common.copy()
        arms[arm][picked]=private[picked]
        assert (arms[arm][docs]!=common[docs]).sum()==k
    gain_order=ordering["centroid_gain"]
    return arms,{"eligible":len(eligible),"private_budget":k,
                 "centroid_gain_docs":eligible[gain_order[:k]].tolist(),
                 "centroid_gain_cutoff":float(gain[gain_order[k-1]]) if k else None,
                 "eligible_with_zero_gain":int((gain==0).sum())}

def decide(rows):
    totals={arm:{k:sum(r["arms"][arm][k] for r in rows) for k in METRICS} for arm in ARMS}
    delta={}
    for base in ("common","private","random","cutoff"):
        differences=np.array([[r["arms"]["centroid_gain"][k]-r["arms"][base][k] for k in METRICS] for r in rows])
        sample=np.random.default_rng(20261221).integers(N,size=(5000,N))
        boot=differences[sample].mean(axis=1)
        delta[base]={"centroid_gain_minus_baseline":dict(zip(METRICS,differences.sum(axis=0).tolist())),
                     "gain_query_win_tie_loss":[int((differences[:,0]>0).sum()),int((differences[:,0]==0).sum()),int((differences[:,0]<0).sum())],
                     "mean_delta_pct_recall_bootstrap95":(10*np.percentile(boot[:,0],[2.5,97.5])).tolist()}
    return totals,delta

def run():
    cache=CACHE
    src=ROOT/"calibration/anns-maxsim-discovery/pilot_placement.json"
    previous=json.loads(src.read_text())
    train=previous["train_queries"]
    earlier=train+[r["query"] for r in previous["trials"]]+[r["query"] for r in previous["confirmation96"]["trials"]]
    assert len(set(earlier))==len(earlier)==176
    data,truth,hashes=load_data(cache)
    assert hashes==previous["source_sha256"]
    sample=np.random.default_rng(SEED).choice(np.setdiff1d(np.arange(len(data["queries"])),earlier),size=N,replace=False)
    assert not set(sample)&set(earlier)
    ix=cache/"ivf-256-spherical-v1.npz"
    assert sha(ix)==previous["index_sha256"]
    with np.load(ix) as index:
        cells=index["ids"];centers=index["centers"]
    lens=data["doclens"]
    ids=np.arange(len(lens))
    owner=np.repeat(ids,lens)
    key=owner*len(centers)+cells
    counts=np.bincount(key,minlength=len(lens)*len(centers)).reshape(len(lens),-1)
    occupied=[np.flatnonzero(row) for row in counts]
    order=np.argsort(key,kind="stable")
    cells=cells[order]
    source=data["documents"][order]
    votes=np.zeros_like(counts)
    for qid in train:
        q=data["queries"][qid,:data["query_lens"][qid]]
        selected=shortlist(q,centers,counts,occupied)[3]
        votes[ids,selected]+=1
    common=votes.argmax(axis=1)
    hot=cells==common[owner]
    assert hot.sum()==previous["moved_rows"]==11036
    inverse=np.empty_like(owner)
    inverse[np.r_[np.flatnonzero(hot),np.flatnonzero(~hot)]]=np.arange(len(owner))
    npages=(len(owner)*ROW+PAGE-1)//PAGE
    results=[]
    for qid in sample:
        qid=int(qid)
        q=data["queries"][qid,:data["query_lens"][qid]]
        docs,orig,needed,private,sim=shortlist(q,centers,counts,occupied)
        pilots,details=allocation(docs,sim,orig,private,common,qid)
        # Selection precedes access to raw document vectors, token dot products, and gold labels.
        ref=np.flatnonzero(np.isin(owner,docs))
        owners=np.searchsorted(docs,owner[ref])
        starts=np.r_[0,np.cumsum(lens[docs])[:-1]]
        position=inverse[ref]
        pa,pb=position*ROW//PAGE,((position+1)*ROW-1)//PAGE
        dots=q@source[ref].astype(np.float32).T
        gt=truth[(truth[:,0]==qid)&(truth[:,2]<=10)]
        gold=gt[:,1].astype(int)
        inside=np.isin(gold,docs)
        actual=np.maximum.reduceat(dots,starts,axis=1).sum(axis=0,dtype=np.float64)
        assert np.allclose(actual[np.searchsorted(docs,gold[inside])],gt[inside,3],rtol=0,atol=3e-5)
        arms={}
        for a,pilot in pilots.items():
            arm=run_arm(f"packed_cell_{WIDTH}",pa,pb,npages,docs,owners,cells[ref],starts,dots,sim,orig,needed,private,pilot,gold)
            arms[a]=arm
        results.append({"qid":qid,"eligible":details,"arms":arms})
        if len(results)%8==0:print("queries",len(results),flush=True)
    totals,comparison=decide(results)
    record={"sample_seed":SEED,"query_count":len(sample),"excluded_query_ids":earlier,"candidate_count":K,"continuation":WIDTH,
            "verify_count":VERIFY,"max_private_budget":BUDGET,"rule":"For documents with distinct private and common centroids, choose up to 128 by descending sum over query token positions of max(0, private centroid similarity minus common centroid similarity); ties by doc id. Cutoff ranks by |centroid rank-383.5|. Random is seeded per query.",
            "physical_layout":"Identical single-copy training-selected packed layout in all arms, 192 bytes/FP16 token row, 4096 bytes/page. Adjacent new pages merged within each stage, with no gap overread, request-size ceiling or timing model. All paid rows available to all query positions in active docs. Gold only for evaluation; existing calibrated candidate set remains an upper bound.",
            "source_sha256":hashes,"index_sha256":sha(ix),"upstream_sha256":sha(src),"run_arm_module_sha256":sha(ROOT/"calibration/anns-maxsim-discovery/pilot_placement.py"),
            "totals":totals,"paired":comparison,"rows":results}
    (OUT/"mixed_pilot.json").write_text(json.dumps(record,separators=(",",":"))+"\n")
    print(json.dumps({"totals":totals,"comparison":comparison},indent=2),flush=True)
if __name__=="__main__":
    with threadpool_limits(limits=2):run()
