"""Check which exact MaxSim stopping conditions actually change after paid document validation."""
import argparse
import json
from pathlib import Path

import numpy as np

from scifact_oracle import COUNT, HERE, K, ROOT, SEED, load_data

EPS32=np.finfo(np.float32).eps/2
DIMS=96
GAMMA=(2*DIMS*EPS32)/(1-2*DIMS*EPS32)


def stable(values):
    return np.argsort(-values,kind="stable")


def state_at(depth,first_hi,token_ids,owners):
    seen=first_hi<=depth
    # The deterministic small prefix resolves all tie ambiguity there. Beyond it,
    # unknown tie membership is kept as unobserved, with its safe upper bound.
    n=min(depth,token_ids.shape[1])
    if n:
        for j,row in enumerate(token_ids[:,:n]):
            seen[j,owners[row]]=True
    return seen


def cross(query,documents,token_ids,owners,floor,radii,depth,ndoc):
    # Pay for each distinct returned token's vector once. Previously revealed same-pair
    # sorted-stream entries do not need to be recomputed by a cache-aware implementation.
    unique=np.unique(token_ids[:,:depth])
    assert len(unique)>0
    which=owners[unique]
    actual=query.astype(np.float64) @ np.array(documents[unique],dtype=np.float64).T
    lower=np.broadcast_to(floor[:,None],(len(query),ndoc)).copy()
    for j,row in enumerate(actual):
        # Independent double dot, minus an outward error margin for the official FP32 scorer.
        np.maximum.at(lower[j],which,row-GAMMA*radii[j])
    dots=len(query)*(len(unique)-depth)
    return lower,np.bincount(which,minlength=ndoc),len(unique),dots


def beats(score_a,id_a,score_b,id_b):
    return score_a>score_b or (score_a==score_b and id_a<id_b)


def certify(lo,up,discovered,next_sum,exact_rank):
    rank=stable(lo)
    top=rank[:K]
    outside=rank[K:]
    # Fixed row ID is the agreed tie breaker. Every outsider has to lose to the
    # weakest *possible* winner before the unordered set is certified.
    contender=outside[np.lexsort((outside,-up[outside]))[0]]
    safe=beats(lo[top[-1]],top[-1],up[contender],contender)
    ordered=safe and all(beats(lo[a],a,up[b],b) for a,b in zip(top,top[1:]))
    kth=lo[top[-1]]
    frontier_proof=kth>next_sum
    no_unseen=frontier_proof or bool(np.all(discovered))
    if no_unseen:
        assert np.all(discovered[exact_rank[:K]])
    if safe:
        assert set(top)==set(exact_rank[:K])
    if ordered:
        assert np.array_equal(top,exact_rank[:K])
    return no_unseen,frontier_proof,safe,ordered,float(kth)


def verify_candidates(lo,up,seen,known,kept,budget):
    available=seen & ~known
    picks=[]
    # Two deterministic, non-oracle priorities: high established lower bound to
    # seed kth; then high possible upper bound to settle serious competitors.
    for order,target in [(stable(lo),budget//2),(stable(up),budget)]:
        for d in order:
            if available[d] and not kept[d]:
                kept[d]=True
                picks.append(int(d))
                if len(picks)>=target:
                    break
    return np.array(picks,dtype=np.int32)


def run(query_index,row,policy,lengths,owners,cross_state,floor,expected):
    docmax=row["docmax"]
    first=row["first_hi"]
    ranked_tokens=row["top_token_ids"]
    frontier=row["frontier"]
    grid=row["grid"]
    raw_exact=docmax.sum(axis=0,dtype=np.float64)
    exact_rank=stable(raw_exact)
    assert np.array_equal(exact_rank[:K],expected)
    start,use_cross,budget=policy
    doc_known=np.zeros(len(lengths),dtype=bool)
    tokens_retained=np.zeros(len(lengths),dtype=np.int32)
    extra_lo=np.broadcast_to(floor[:,None],docmax.shape)
    paid={"cross_unique_tokens":0,"cross_extra_token_dots":0,"validation_docs":0,
          "validation_extra_token_dots":0,"validation_dots_without_cached_cross_scores":0,
          "validation_new_token_vectors":0}
    stops={}
    checkpoints={}
    fixed={}
    labels=("unseen_excluded","unseen_excluded_using_bound","unordered_set","ordered_ids")
    for ix,read in enumerate(grid):
        r=int(read)
        hit=state_at(r,first,ranked_tokens,owners)
        discovered=hit.any(axis=0)
        if r==start and use_cross:
            extra_lo,tokens_retained,paid["cross_unique_tokens"],paid["cross_extra_token_dots"]=cross_state
        # An observed maximum in a perfectly sorted list is final for its component.
        component_low=np.where(hit,docmax,extra_lo)
        low=component_low.sum(axis=0,dtype=np.float64)
        high=np.where(hit,docmax,frontier[:,ix,None]).sum(axis=0,dtype=np.float64)
        assert np.all(low<=raw_exact+1e-12) and np.all(raw_exact<=high+1e-12)
        if r==start and budget:
            ids=verify_candidates(low,high,discovered,hit.all(axis=0),doc_known,budget)
            missing=(~hit[:,ids]).sum(axis=0)
            remaining=lengths[ids]-tokens_retained[ids]
            paid["validation_docs"]=len(ids)
            paid["validation_extra_token_dots"]=int(missing @ remaining)
            paid["validation_dots_without_cached_cross_scores"]=int(missing @ lengths[ids])
            paid["validation_new_token_vectors"]=int(remaining.sum())
        low[doc_known]=raw_exact[doc_known]
        high[doc_known]=raw_exact[doc_known]
        if r==start:
            proposed=stable(low)[:K]
            unfinished=discovered & ~hit.all(axis=0)
            unknown_components=(~hit[:,unfinished]).sum(axis=0)
            unread=lengths[unfinished]-tokens_retained[unfinished]
            fixed={"discovered_docs":int(discovered.sum()),
                   "recall_if_all_discovered_scored":float(np.mean(discovered[expected])),
                   "remaining_dots_to_validate_all_from_prefix_before_paid_batch":int(unknown_components@unread),
                   "recall_by_highest_current_lower_bounds":len(set(proposed)&set(expected))/K,
                   "exact_order_by_highest_current_lower_bounds":bool(np.array_equal(proposed,expected))}
            if budget:
                settled=np.flatnonzero(doc_known|hit.all(axis=0))
                fixed_order=settled[stable(raw_exact[settled])[:K]]
                fixed["recall_if_only_verified_and_already_settled_returned"]=len(set(fixed_order)&set(expected))/K
                fixed["exact_order_if_only_verified_and_already_settled_returned"]=bool(np.array_equal(fixed_order,expected))
        no_unseen,frontier_proof,safe,ordered,kth=certify(
            low,high,discovered,float(row["unseen_bound"][r]),exact_rank)
        for label,flag in zip(labels,(no_unseen,frontier_proof,safe,ordered)):
            if flag and label not in stops:
                stops[label]={"depth":r,"token_pairs_revealed":r*len(docmax),
                              "discovered_docs":int(discovered.sum()),"kth":kth,
                              "paid_work":dict(paid)}
        if r in (256,512,1024,2048,4096):
            # Count unresolved seen outsiders vs the ten provisional winners, not including the unseen population.
            winners=stable(low)[:K]; losers=discovered.copy(); losers[winners]=False
            checkpoints[r]={"discovered_docs":int(discovered.sum()),"kth":kth,
                            "seen_outsiders_upper_ge_kth":int(np.sum(losers & (high>=kth))),
                            "no_unseen":no_unseen,"set_certified":safe,"ordered_certified":ordered}
        if ordered and len(stops)==4:
            break
    assert len(stops)==4
    return {"qidx":query_index,"stops":stops,"checkpoints":checkpoints,"fixed":fixed}


def distribution(values):
    return {"median":float(np.median(values)),"mean":float(np.mean(values)),
            "p90":float(np.quantile(values,.9)),"min":float(np.min(values)),"max":float(np.max(values))}


def summarize(trials,document_count):
    stops={}
    for label in ["unseen_excluded","unseen_excluded_using_bound","unordered_set","ordered_ids"]:
        rr=[r["stops"][label] for r in trials]
        fields=["depth","token_pairs_revealed","discovered_docs"]
        out={k:distribution([r[k] for r in rr]) for k in fields}
        out["discovered_fraction"]=distribution([r["discovered_docs"]/document_count for r in rr])
        for k in rr[0]["paid_work"]:
            out[k]=distribution([r["paid_work"][k] for r in rr])
        out["extra_document_payload_bytes_mean"]=(out["cross_unique_tokens"]["mean"]+
                                                   out["validation_new_token_vectors"]["mean"])*2*DIMS
        stops[label]=out
    checkpoint={}
    for r in [256,512,1024,2048,4096]:
        cs=[t["checkpoints"][r] for t in trials if r in t["checkpoints"]]
        if cs:
            checkpoint[r]={"queries_observed":len(cs),
                           "unseen_excluded_by_now":sum(t["stops"]["unseen_excluded"]["depth"]<=r for t in trials),
                           "set_certified_by_now":sum(t["stops"]["unordered_set"]["depth"]<=r for t in trials),
                           "order_certified_by_now":sum(t["stops"]["ordered_ids"]["depth"]<=r for t in trials),
                           "discovered_fraction_median_among_observed":float(np.median([z["discovered_docs"]/document_count for z in cs])),
                           "seen_outsiders_upper_ge_kth_median_among_observed":float(np.median([z["seen_outsiders_upper_ge_kth"] for z in cs]))}
    fixed={key:distribution([float(t["fixed"][key]) for t in trials]) for key in trials[0]["fixed"]}
    return {"stops":stops,"checkpoints":checkpoint,"fixed_depth_empirical":fixed}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=ROOT/"build/anns-maxsim-discovery")
    parser.add_argument("--out",type=Path,default=HERE/"prefix-feedback.json")
    args=parser.parse_args()
    arrays,gt,hashes=load_data(args.cache)
    docs=arrays["documents"]; lengths=arrays["doclens"].astype(np.int64)
    owners=np.repeat(np.arange(len(lengths),dtype=np.int32),lengths)
    R=max(float(np.linalg.norm(np.asarray(docs[s:s+8192],dtype=np.float64),axis=1).max())
          for s in range(0,len(docs),8192))
    queries=np.random.default_rng(SEED).choice(len(arrays["queries"]),size=COUNT,replace=False)
    policies={"stream_only":(256,False,0),"verify32_at256":(256,False,32),
              "reuse_at256":(256,True,0),"reuse_verify32_at256":(256,True,32),
              "reuse_verify128_at256":(256,True,128),"reuse_at512":(512,True,0),
              "reuse_verify32_at512":(512,True,32),"reuse_verify128_at512":(512,True,128)}
    runs={name:[] for name in policies}
    for idx in queries:
        q=int(idx)
        with np.load(args.cache/f"query-{q:03d}.npz") as data:
            row={key:data[key] for key in ["docmax","first_hi","top_token_ids","frontier","grid","unseen_bound"]}
        query=arrays["queries"][q,:arrays["query_lens"][q]]
        radii=R*np.linalg.norm(query.astype(np.float64),axis=1)
        floor=-(1+GAMMA)*radii
        truth=gt[(gt[:,0]==q)&(gt[:,2]<=K),1].astype(np.int32)
        cache={d:cross(query,docs,row["top_token_ids"],owners,floor,radii,d,len(lengths)) for d in [256,512]}
        for name,policy in policies.items():
            runs[name].append(run(q,row,policy,lengths,owners,cache[policy[0]],floor,truth))
    summaries={k:summarize(v,len(lengths)) for k,v in runs.items()}
    comparisons={}
    for base,test in [("stream_only","verify32_at256"),("stream_only","reuse_at256"),
                      ("reuse_at256","reuse_verify32_at256"),("reuse_at256","reuse_verify128_at256"),
                      ("reuse_at512","reuse_verify32_at512"),("reuse_at512","reuse_verify128_at512")]:
        deltas={}
        for metric in ["unseen_excluded","unordered_set","ordered_ids"]:
            a=np.array([r["stops"][metric]["depth"] for r in runs[base]])
            b=np.array([r["stops"][metric]["depth"] for r in runs[test]])
            assert np.all(b<=a)
            deltas[metric]={"earlier":int(np.sum(b<a)),"same":int(np.sum(a==b)),
                            "stream_pairs_saved_per_query":distribution((a-b)*32)}
        comparisons[test+"_vs_"+base]=deltas
    compact={name:[{"qidx":r["qidx"], "grid_stop_depths":[r["stops"][label]["depth"] for label in
                                ["unseen_excluded","unseen_excluded_using_bound","unordered_set","ordered_ids"]]}
                         for r in trials] for name,trials in runs.items()}
    report={"source":"scifact_oracle.py same pinned HF archive and PCG64 query order; run it first to create per-query caches",
            "input_sha256":hashes,"queries":COUNT,"documents":len(lengths),"document_tokens":len(docs),
            "largest_document_token_norm":R,"policies":policies,
            "definitions":"All methods receive the same ideal exact sorted document-token stream for each emitted query token. Read equal depths on the stored power-of-two grid and the final corpus length; stop depths are first tested checkpoints, not precise minimum ranks. A document's first score in a stream is its exact per-query-token maximum. Previously unseen components have a Cauchy norm floor with an outward FP32 dot rounding allowance. Their upper bound is that stream's next remaining score. Ties at the stream boundary: exact small-prefix token IDs through depth 512; beyond, only a document whose full tied group has passed or a known small-prefix hit is guaranteed seen.",
            "certificates":"unseen_excluded = a lower-bound 10th beats the sum of remaining stream frontiers, or all document IDs seen. This only certifies candidate discovery. unordered_set additionally separates the 10 highest lower bounds from every outsider upper bound, including previously seen competitors. ordered_ids also separates each adjacent winner's lower vs the next winner's upper, with document ID resolving equal scores. Verify all certified sets/orders against the published/exhaustive MaxSim top10.",
            "verification":"One paid batch at the specified depth: take half of the configured budget by highest established lower bound, then fill it by highest possible upper bound, each from distinct seen documents not yet complete. Fully recover the selected document scores via the official component maxima for replay. Charge each unsettled query-token dimension times unscored document token rows. No unrevealed scores enter selection.",
            "token_reuse":"At a fixed prefix once, lookup every distinct document token in the union of the 32 emitted prefixes and score it against every query token. A maximum over these actual pairs gives an extra feasible per-document/component lower bound; use exact FP64 dots minus a conservative FP32 rounding allowance. Charge each new pair after subtracting all original sorted-prefix pairs. The matched verification arm receives and pays for the same token work. Shared decoded token vectors and all their cross-scores are retained for later validation. Prefix union, threshold decisions, scores, and counts are identical between arms up to their intervention.",
            "ledger":"Each sorted token stream entry is one returned score/ID, not one physical ANN dot. Token dots and payload reads for token reuse and document refinement are priced separately. The payload model uses stored FP16 at 96D (192 bytes/token); counts deduplicated rows, assumes perfect retention of cross-scored rows and one fetch per new row, excludes IDs, metadata, score heaps and routing. No measured index traversal, service speed or recall of approximate token streams.",
            "cost_sensitivity":"The optimistic validation_extra_token_dots assumes cached component scores are reusable with identical scorer arithmetic. validation_dots_without_cached_cross_scores re-scores all selected document rows for unresolved query components. The cross-reuse payload column assumes sorted postings initially deliver only score and ID; token vectors already available through routing would reduce marginal payload. The reference replay uses stored maxima for selected documents and prices these accesses analytically.",
            "fixed_depth_empirical":"At the policy's fixed 256 or 512 depth, rank all IDs by their current lower bound, optionally return only verified or already fully observed document IDs, or score all surfaced documents. These report empirical retrieval and rank agreement with exhaustive ground truth. They do not claim certificates for the omitted population.",
            "summary":summaries,"paired":comparisons,"per_query_grid_stops":compact}
    args.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
