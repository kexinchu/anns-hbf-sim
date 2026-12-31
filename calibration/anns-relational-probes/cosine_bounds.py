"""Favorable ceiling on pruning MovieLens co-liker regions with an already known top-10 threshold."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from movielens import HERE, ROOT, REGIONS, graph_and_queries, load_data, csr, vector_data


def summary(records):
    def dist(values):
        v=np.array(values)
        return {"min":float(v.min()),"median":float(np.median(v)),"p75":float(np.quantile(v,.75)),
                "p95":float(np.quantile(v,.95)),"max":float(v.max()),"mean":float(v.mean())}
    output={}
    for m in [2,8,32,128]:
        rr=[r for r in records if r["m"]==m]
        output[str(m)]={"full_top10_templates":len(rr),
                        "total_candidate_rows":sum(r["candidate_rows"] for r in rr),
                        "nonempty_regions":dist([r["regions"] for r in rr]),
                        "final_kth_cosine":dist([r["kth_cosine"] for r in rr])}
        for arm in ["static_ball","tightened_ball","exact_max"]:
            region=[r[arm][0] for r in rr]
            rows=[r[arm][1] for r in rr]
            output[str(m)][arm]={
                "queries_with_any_pruning":sum(z>0 for z in rows),
                "pruned_regions_per_query":dist(region),
                "pruned_rows_per_query":dist(rows),
                "pruned_row_fraction_per_query":dist([z/r["candidate_rows"] for z,r in zip(rows,rr)]),
                "pooled_pruned_rows":sum(rows),
                "pooled_pruned_row_fraction":sum(rows)/sum(r["candidate_rows"] for r in rr)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=ROOT/"build/anns-relational-probes")
    parser.add_argument("--model-cache",type=Path,default=ROOT/"build/anns-cross-feedback/native-search-traces")
    parser.add_argument("--out",type=Path,default=HERE/"cosine-bounds.json")
    args=parser.parse_args()
    movie_ids,texts,ratings=load_data(args.cache/"ml-1m.zip")
    g_users,g_movies,pairs=graph_and_queries(movie_ids,ratings)
    ip,iu=csr(g_movies); degree=np.diff(ip)
    relation=csr_matrix((np.ones(len(iu),dtype=np.int32),iu,ip), shape=(len(movie_ids),len(g_users)))
    overlaps=(relation @ relation[[s for _,s,_ in pairs]].T).toarray().T
    with threadpool_limits(limits=1):
        source,labels,_=vector_data(texts,args.model_cache)
        v=source.astype(np.float64)
        v/=np.linalg.norm(v,axis=1,keepdims=True)
        centers=np.array([v[labels==i].mean(0) for i in range(REGIONS)])
        centers/=np.linalg.norm(centers,axis=1,keepdims=True)
        angles=np.arccos(np.clip(np.einsum("ij,ij->i",v,centers[labels]),-1,1))
        radii=np.zeros(REGIONS)
        np.maximum.at(radii,labels,angles)
        anchor=[a for _,_,a in pairs]
        cosine=v[anchor] @ v.T
        center_angle=np.arccos(np.clip(v[anchor] @ centers.T,-1,1))
        # Check that float64 exact ranking and the original float32 gate give identical ordered gold.
        score32=source[anchor] @ source.T
    records=[]
    eps=1e-10
    full_hashes=0
    for q,(_,seed,anchor) in enumerate(pairs):
        for m in [2,8,32,128]:
            eligible=overlaps[q]>=m
            eligible[[seed,anchor]]=False
            if eligible.sum()<10:
                continue
            ids=np.flatnonzero(eligible)
            top=ids[np.argsort(-cosine[q,ids],kind="stable")[:10]]
            top32=ids[np.argsort(-score32[q,ids],kind="stable")[:10]]
            full_hashes+=int(np.array_equal(top,top32))
            threshold=cosine[q,top[-1]]
            candidates=degree>=m
            candidates[[seed,anchor]]=False
            nn=np.bincount(labels[candidates],minlength=REGIONS)
            present=nn>0
            actual=np.full(REGIONS,-np.inf)
            np.maximum.at(actual,labels[candidates],cosine[q,candidates])
            tight=np.zeros(REGIONS)
            np.maximum.at(tight,labels[candidates],angles[candidates])
            def sphere(radius):
                return np.minimum(1.0,np.cos(np.maximum(0.0,center_angle[q]-radius))+eps)
            static=sphere(radii)
            local=sphere(tight)
            assert np.all(actual[present]<=local[present]+eps) and np.all(local[present]<=static[present]+eps)
            rr={"q":q,"m":m,"candidate_rows":int(nn.sum()),"regions":int(present.sum()),
                "kth_cosine":float(threshold)}
            for name,cap in [("static_ball",static),("tightened_ball",local),("exact_max",actual)]:
                pruned=present & (cap+eps<threshold)
                assert not pruned[labels[top]].any()
                rr[name]=[int(pruned.sum()),int(nn[pruned].sum())]
            records.append(rr)
    assert full_hashes==len(records)
    out={"source":"movielens.json; identical 256 templates, 32 title/genre KMeans assignments, membership graph and m grid.",
         "scope":"For every complete top10 we reveal final tenth legal cosine before search. Candidate rows pass the cheap global movie-degree>=m test and exclude the anchor and seed. Empty regions are counted only as empty and never as geometrically pruned.",
         "static_ball":"Normalize each region mean; radius is its maximum angular distance over the full catalog. The precomputed sphere intentionally still covers seed and anchor; neither contributes a counted row or to exact region-max. Upper bound cos(max(0,angle(q,center)-radius)).",
         "tightened_ball":"Same center; maximum angular radius taken only over the very same degree-filtered, seed/anchor-excluded candidates as exact_max. A more favorable bound, attainable from radius-sorted region rows per m with seed/anchor removals; no overhead priced.",
         "exact_max":"Per-region maximum query cosine over live candidates, ignoring the expensive co-liker predicate. Computing it here uses all candidate similarities; this is a favorable geometric ceiling, not an online routing primitive. Geometric pruning requires a strict bound below the final threshold, tie cases retained.",
         "numerical_checks":"Renormalize float32 embeddings in float64. Expand cap by 1e-10, prune only if cap+1e-10 < kth threshold. Assert exact_max <= tightened_ball <= static_ball for each nonempty query region and no oracle top-10 in any pruned region. Float64 and preceding float32 ordered legal top10 all match.",
         "total_full_top10_cases":len(records),"ordered_float32_gold_matches":full_hashes,
         "full_catalog_radius_degrees_min_median_max":list(np.rad2deg([radii.min(),np.median(radii),radii.max()])),
         "by_threshold":summary(records)}
    args.out.write_text(json.dumps(out,indent=2)+"\n")
    (args.cache/"cosine-bounds-trials.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))


if __name__=="__main__":
    main()
