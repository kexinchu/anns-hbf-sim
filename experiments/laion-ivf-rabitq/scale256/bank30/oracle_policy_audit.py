"""Independent CPU reconstruction of each live selector's four actual credit-limited decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from oracle import BANKS, OUTPUT


def audit(path):
    with np.load(path) as f:
        d=dict(f)
    n=len(d["stage_reveal_ns"])
    summaries={}
    for arm in ("score","bank","trace"):
        lhs=d["legacy_short_ids"]; rhs=d[arm+"_short_ids"]
        sl=d["legacy_short_scores"];sr=d[arm+"_short_scores"]
        same=0
        for i in range(len(lhs)):
            common,a,b=np.intersect1d(lhs[i],rhs[i],assume_unique=True,return_indices=True)
            assert len(set(lhs[i]))==len(set(rhs[i]))==512
            np.testing.assert_array_equal(sl[i,a],sr[i,b])
            if len(common)==512:
                same+=1
            else:
                cut=sl[i].max()
                assert cut==sr[i].max()
                assert (sl[i,~np.isin(lhs[i],common)]==cut).all()
                assert (sr[i,~np.isin(rhs[i],common)]==cut).all()
        summaries[arm]=dict(identical_short_sets=same,cutoff_tie_rows=len(lhs)-same)
    total=0
    for row in range(n):
        def events(arm,field):
            start,end=d[f"{arm}_page_offsets"][row:row+2]
            return d[f"{arm}_{field}"][start:end]
        old=events("delta","page_ids")
        assert len(np.unique(old))==len(old)
        total+=len(old)
        ids=np.r_[old,events("pool","page_ids")]
        assert ((ids>=7_500_000+6_500_000//8)&(ids<7_500_000+30_000_000//8)).all()
        scores=np.r_[events("delta","score"),events("pool","score")]
        gids=np.r_[events("delta","group"),events("pool","group")]
        assert np.isfinite(scores).all()
        pages,inverse=np.unique(ids,return_inverse=True)
        for policy,arm in enumerate(("score","bank")):
            chosen=events(arm,"page_ids")
            assert len(np.unique(chosen))==len(chosen)==len(old)
            groups=events(arm,"group")
            sent=np.zeros(len(pages),dtype=bool)
            best=np.full(len(pages),np.inf,"f4")
            for wave,g in enumerate(d["selector_stage_group"][row,policy]):
                mask=gids==g
                np.minimum.at(best,inverse[mask],scores[mask])
                visible=np.isfinite(best)
                pending=visible & ~sent
                cap=np.count_nonzero(events("delta","group")==g)
                assert d["selector_stages_ns"][row,policy,wave,2]==cap
                assert d["selector_stages_ns"][row,policy,wave,3]==visible.sum()
                candidates=np.flatnonzero(pending)
                keys=best[candidates].copy()
                if arm=="bank":
                    counts=np.bincount(pages[visible]%BANKS,minlength=BANKS)
                    credits=np.minimum(3,counts[pages[candidates]%BANKS]-1).astype("f4")
                    keys-=np.float32(.04)*credits
                order=np.lexsort((pages[candidates],keys))[:cap]
                predicted=candidates[order]
                np.testing.assert_array_equal(np.sort(pages[predicted]),np.sort(chosen[groups==g]))
                sent[predicted]=True
    return dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),microbatches=n,
                issuance_credits_per_policy=total,exact_per_wave_decision_set_checks=n*4*2,
                early_candidates_all_cold=True,score_by_shared_short_id_exact=True,short_parity=summaries)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("trace",type=Path,nargs="?",default=Path("build/bank30/kernel/trace.npz"))
    args=p.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    result=json.dumps(audit(args.trace),indent=2)+"\n"
    (OUTPUT/(args.trace.stem+".policy_audit.json")).write_text(result)
    print(result,end="")
