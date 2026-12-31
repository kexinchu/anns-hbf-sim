"""Replay causal top-10 feedback between a certified vector bound and regional two-hop materialization."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from movielens import HERE, ROOT, REGIONS, csr, graph_and_queries, load_data, vector_data
from scalar_bounds import EPS, quantize


@njit
def materialize_for_audit(seed, ip, iu, rp, ri):
    # Each returned region is a physically separate replayable counter/result slice.
    # Simulate its constituent seed-user visits and per-user bucket traversal, not a
    # dense join estimate. Replay charges the slice only when its gate opens.
    counts=np.zeros(len(ip)-1,dtype=np.int32)
    edges=np.zeros(REGIONS,dtype=np.int64)
    for r in range(REGIONS):
        for i in range(ip[seed],ip[seed+1]):
            key=iu[i]*REGIONS+r
            for j in range(rp[key],rp[key+1]):
                counts[ri[j]]+=1
                edges[r]+=1
    return counts,edges


@njit
def can_prune(ids, bounds, threshold):
    for slot, item in enumerate(ids):
        if bounds[item] + EPS >= threshold:
            return False, slot + 1
    return True, len(ids)


def run(mode, ordered_regions, candidates, bounds, score, counts, m, region_edges, seed_degree):
    top=np.empty(0,dtype=np.int64)
    first_at=None
    first_score=None
    previous=None
    ledger=defaultdict(int)
    if seed_degree<m:
        return ledger,top,first_at
    for ordinal,r in enumerate(ordered_regions,1):
        ids=candidates[r]
        if not len(ids):
            continue
        if mode!="none" and first_score is not None:
            threshold=first_score if mode=="frozen" else previous
            ledger["bound_checks"]+=1
            # No block qualification, full-vector score, or later cap enters this gate.
            pruned,scanned=can_prune(ids,bounds,threshold)
            ledger["summary_rows"]+=scanned
            if pruned:
                ledger["blocks_pruned"]+=1
                continue
        # Access to regional predicate is gated above. Only eligible movies here are scored exactly.
        ledger["blocks_materialized"]+=1
        ledger["seed_id_visits"]+=seed_degree
        ledger["bucket_lookups"]+=seed_degree
        ledger["user_to_movie_posting_visits"]+=int(region_edges[r])
        qualified=ids[counts[ids]>=m]
        ledger["exact_vectors"]+=len(qualified)
        if not len(qualified):
            continue
        merged=np.r_[top,qualified]
        top=merged[np.lexsort((merged,-score[merged]))[:10]]
        if len(top)==10:
            kth=float(score[top[-1]])
            if first_score is None:
                first_at=ordinal
                first_score=kth
            elif kth>previous:
                ledger["later_threshold_increases"]+=1
            assert previous is None or previous<=kth
            previous=kth
    return ledger,top,first_at


FIELDS=["blocks_materialized","blocks_pruned","bound_checks","summary_rows","seed_id_visits",
        "bucket_lookups","user_to_movie_posting_visits","exact_vectors","later_threshold_increases"]


def aggregate(cases):
    modes=["none","frozen","updated"]
    result={"cases":len(cases)}
    first=[r["first_at"] for r in cases if r["first_at"] is not None]
    result["first_top10_reached"]={"cases":len(first),
        "block_ordinal_min_median_p75_p95_max":
            [float(v) for v in np.quantile(first,[0,.5,.75,.95,1])] if first else None,
        "block_ordinal_counts":{str(i):first.count(i) for i in sorted(set(first))}}
    for mode in modes:
        sums={key:sum(r[mode].get(key,0) for r in cases) for key in FIELDS}
        sums["summary_code_bytes"]=384*sums["summary_rows"]
        sums["summary_residual_bytes"]=4*sums["summary_rows"]
        sums["summary_total_bytes"]=388*sums["summary_rows"]
        sums["logical_adjacency_entries"]=sums["seed_id_visits"]+sums["user_to_movie_posting_visits"]
        # The counter is incremented once per traversed user-to-movie relation entry.
        result[mode]=sums
    for base,test in [("none","frozen"),("none","updated"),("frozen","updated")]:
        result[test+"_vs_"+base]={k:result[base][k]-result[test][k] for k in
                ["blocks_materialized","seed_id_visits","bucket_lookups","user_to_movie_posting_visits",
                 "logical_adjacency_entries","exact_vectors"]}
        result[test+"_vs_"+base]["additional_summary_bytes"]=result[test]["summary_total_bytes"]-result[base]["summary_total_bytes"]
    result["updated_saves_more_than_frozen_cases"]=sum(r["updated"].get("blocks_materialized",0)<r["frozen"].get("blocks_materialized",0) for r in cases)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=ROOT/"build/anns-relational-probes")
    parser.add_argument("--model-cache",type=Path,default=ROOT/"build/anns-cross-feedback/native-search-traces")
    parser.add_argument("--reference",type=Path,default=HERE/"movielens.json")
    parser.add_argument("--out",type=Path,default=HERE/"causal-blocks.json")
    args=parser.parse_args()
    previous=json.loads(args.reference.read_text())
    movies,text,ratings=load_data(args.cache/"ml-1m.zip")
    users,items,pairs=graph_and_queries(movies,ratings)
    ip,iu=csr(items); degree=np.diff(ip)
    graph=csr_matrix((np.ones(len(iu),dtype=np.int32),iu,ip),shape=(len(movies),len(users)))
    truth=(graph @ graph[[s for _,s,_ in pairs]].T).toarray().T
    with threadpool_limits(limits=1):
        source,labels,_=vector_data(text,args.model_cache)
        v=source.astype(np.float64)
        v/=np.linalg.norm(v,axis=1,keepdims=True)
        centers=np.array([v[labels==i].mean(0) for i in range(REGIONS)])
        centers/=np.linalg.norm(centers,axis=1,keepdims=True)
        qv=v[[a for _,_,a in pairs]]
        ordered=np.argsort(-(qv @ centers.T),axis=1,kind="stable")
        scores=qv @ v.T
        xhat,norm,meta=quantize(v,8)
        bounds=qv @ xhat.T + norm[None,:]+EPS
    assert np.all(bounds>=scores)
    region_lists=[[] for _ in range(len(users)*REGIONS)]
    for u,ms in enumerate(users):
        for i in ms:
            region_lists[u*REGIONS+labels[i]].append(i)
    rp,ri=csr(region_lists)
    rec=[]
    for q,(_,seed,anchor) in enumerate(pairs):
        counts,region_edges=materialize_for_audit(seed,ip,iu,rp,ri)
        assert np.array_equal(counts,truth[q])
        for m in [2,8,32,128]:
            allowed=degree>=m
            allowed[[seed,anchor]]=False
            grouped=[np.flatnonzero(allowed&(labels==r)) for r in range(REGIONS)]
            exact_ids=np.flatnonzero(allowed & (truth[q]>=m))
            gold=exact_ids[np.argsort(-scores[q,exact_ids],kind="stable")[:10]]
            row={"q":q,"m":m,"n_returned":len(gold)}
            for mode in ["none","frozen","updated"]:
                ledger,top,first=run(mode,ordered[q],grouped,bounds[q],scores[q],counts,m,
                                     region_edges,int(degree[seed]))
                assert np.array_equal(top,gold)
                if "first_at" in row:
                    assert row["first_at"]==first
                row["first_at"]=first
                row[mode]=dict(ledger)
            assert row["updated"].get("blocks_materialized",0)<=row["frozen"].get("blocks_materialized",0)
            rec.append(row)
    summary={}
    for m in [2,8,32,128]:
        section={}
        for key in ["all","full_top10_only"]:
            part=[r for r in rec if r["m"]==m and (key=="all" or r["n_returned"]==10)]
            data=aggregate(part)
            other=previous["by_threshold"][str(m)][key]
            assert other["templates"]==len(part)
            data["reference_plans"]=other["totals"]
            # B can rank only eligible items and need not revisit seed likers for every region.
            assert data["none"]["exact_vectors"]==other["totals"]["B"]["vector_scores_possible"]
            section[key]=data
        summary[str(m)]=section
    report={"source":"same MovieLens test as movielens.json and scalar-bounds.json, 256 held-out actor templates, thresholds 2/8/32/128",
            "validation":{"templates_times_thresholds":len(rec),"three_ordered_top10_or_shorter_checks":3*len(rec),
                          "first_threshold_round_identical_for_all_arms":True,
                          "regionized_overlap_vectors_equal_independent_scipy_product":True},
            "order":"Score 32 normalized region centroids exactly per template then process by descending score (ID breaks ties). Cheap degree metadata excludes impossible candidates beforehand. Seed, anchor omitted. Skip all work for seed degree<m. No shared state across queries.",
            "none":"Always materialize every nonempty candidate region. Count co-likers by enumerating seed users and their indexed movie buckets in that region. Only score eligible movies. Keep current exact top10 at each step.",
            "frozen":"Same exploration order. After 10 valid results, freeze their initial kth cosine. Before materialization read 8-bit per-row bounds in ascending movie-ID order. The first bound >=threshold (with numerical guard) forces opening; prune only if all are below the frozen threshold.",
            "updated":"Same as frozen, using current kth exact legitimate cosine, updated after each opened block. No oracle kth at startup. All variants share an identical first-population block. No query-conditioned information about unopened blocks other than certified prefix-code tests, cheap degree metadata and cluster geometry reaches the decisions.",
            "replay":"Independent full exact similarities/bounds and per-region real posting contributions were precomputed for auditing. The planner consumes counted prefix bounds and materialized region results only. Summary and posting ledgers simulate their logical accesses. No cache-line, throughput, wall-clock, or storage-latency claims.",
            "units":"One seed ID visit and one bucket lookup per seed liker per opened region; one forward movie posting and one count increment per entry in each such bucket, including low-degree or excluded movies. Global eager B visits the seed list once. Per-row code+stored norm 384+4 bytes; shared 1536-byte scale table excluded. Each exact score reads a 384D vector (1536 raw FP32 bytes if uncached). Region center payload 32×1536 B shared +32 dot products per template when active; same for all 3 arms. Region-posting IDs/offsets and bitmap indexes already built. Degree checks, count array access, heap and CPU costs omitted. No cross-region retaining of the seed ID list credited; forward posting, repeated seed and directory counts are separate.",
            "quantizer":meta,"index_assumptions_bytes":previous["small_index_bytes"],
            "reference_plan_note":"A and bitmap rank all cheap-degree-admissible candidates globally then point-verify until 10. B materializes globally then ranks qualified items. Reference byte/visit units differ for bitmap intersections vs scalar postings; no speed comparison inferred.",
            "by_threshold":summary}
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    (args.cache/"causal-block-trials.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rec))


if __name__=="__main__":
    main()
