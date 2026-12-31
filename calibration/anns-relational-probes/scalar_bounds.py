"""Cost and tightness of a residual-certified scalar-quantized cosine bound on MovieLens."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from movielens import HERE, ROOT, REGIONS, csr, graph_and_queries, load_data, vector_data

EPS = 1e-10


def quantize(v, bits):
    """The stored float32 scales define reconstruction. Round stored residual norms upwards."""
    maximum=(1 << (bits-1))-1
    scale=(np.max(np.abs(v),axis=0)/maximum).astype(np.float32)
    scale[scale==0]=1
    codes=np.clip(np.rint(v/scale),-maximum,maximum).astype(np.int8)
    if bits==4:
        assert codes.shape[1]%2==0
        un=codes.astype(np.uint8) & 15
        packed=(un[:,::2] | (un[:,1::2] << 4))
        decoded=np.empty_like(codes)
        decoded[:,::2]=((packed&15).astype(np.int8)<<4)>>4
        decoded[:,1::2]=(packed.astype(np.int8)>>4)
    else:
        packed=codes
        decoded=packed
    assert np.array_equal(decoded,codes)
    xhat=decoded.astype(np.float64)*scale
    norm=np.linalg.norm(v-xhat,axis=1)
    stored=np.nextafter(norm.astype(np.float32),np.float32(np.inf))
    assert np.all(stored>=norm)
    return xhat,stored,{"bits":bits,"code_bytes_per_row":packed.nbytes//len(v),
                        "norm_bytes_per_row":stored.itemsize,"scale_table_bytes":scale.nbytes,
                        "min_mean_max_stored_residual_l2":list(map(float,[stored.min(),stored.mean(),stored.max()]))}


def aggregate(records,meta,filters):
    result={}
    for m in [2,8,32,128]:
        subset=[r for r in records if r["m"]==m]
        rows=sum(r["rows"] for r in subset)
        survivors=[r["pruned_rows"] for r in subset]
        rejected=sum(survivors)
        visited=sum(r["short_circuit_scans"] for r in subset)
        def distribution(key):
            a=[r[key] for r in subset]
            return {"min":int(min(a)),"median":float(np.median(a)),"p95":float(np.quantile(a,.95)),
                    "max":int(max(a)),"mean":float(np.mean(a))}
        def ledger(n):
            code=n*meta["code_bytes_per_row"]
            norm=n*meta["norm_bytes_per_row"]
            table=meta["scale_table_bytes"]*len(subset)
            return {"encoded_rows_examined":n,"code_bytes":code,"row_norm_bytes":norm,
                    "combined_to_full_candidate_fp32_ratio":(code+norm)/(1536*rows),
                    "combined_plus_one_scale_table_per_query_to_full_candidate_fp32_ratio":(code+norm+table)/(1536*rows)}
        expected=filters[str(m)]
        assert len(subset)==expected["full_top10_templates"] and rows==expected["total_candidate_rows"]
        assert sum(r["exact_max_rows"] for r in subset)==expected["exact_max"]["pooled_pruned_rows"]
        assert rejected<=expected["exact_max"]["pooled_pruned_rows"]
        result[str(m)]={"full_top10_templates":len(subset),"total_candidate_rows":rows,
                        "queries_with_any_pruning":sum(x>0 for x in survivors),
                        "pruned_region_distribution":distribution("pruned_regions"),
                        "pruned_row_distribution":distribution("pruned_rows"),
                        "pooled_pruned_rows":rejected,"pooled_pruned_row_fraction":rejected/rows,
                        "exact_max_pooled_pruned_row_fraction":expected["exact_max"]["pooled_pruned_row_fraction"],
                        "full_fp32_candidate_scan_payload_bytes":1536*rows,
                        "full_max_scan":ledger(rows),"threshold_short_circuit_scan":ledger(visited)}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=ROOT/"build/anns-relational-probes")
    parser.add_argument("--model-cache",type=Path,default=ROOT/"build/anns-cross-feedback/native-search-traces")
    parser.add_argument("--bound-reference",type=Path,default=HERE/"cosine-bounds.json")
    parser.add_argument("--out",type=Path,default=HERE/"scalar-bounds.json")
    args=parser.parse_args()
    reference=json.loads(args.bound_reference.read_text())
    movies,text,ratings=load_data(args.cache/"ml-1m.zip")
    users,items,pairs=graph_and_queries(movies,ratings)
    ip,iu=csr(items); degree=np.diff(ip)
    graph=csr_matrix((np.ones(len(iu),dtype=np.int32),iu,ip),shape=(len(movies),len(users)))
    overlaps=(graph @ graph[[s for _,s,_ in pairs]].T).toarray().T
    with threadpool_limits(limits=1):
        source,labels,_=vector_data(text,args.model_cache)
        v=source.astype(np.float64)
        v/=np.linalg.norm(v,axis=1,keepdims=True)
        anchors=v[[a for _,_,a in pairs]]
        scores=anchors @ v.T
        arms={}
        for bits in [4,8]:
            xhat,norm,meta=quantize(v,bits)
            # Block scores are evaluated in double precision from the persisted representation.
            bound=anchors @ xhat.T + norm.astype(np.float64)[None,:] + EPS
            max_overshoot=float(np.max(scores-bound))
            assert max_overshoot <= 0
            arms[bits]=(bound,meta|{"max_true_score_minus_bound":max_overshoot})
    by_arm={}
    for bits,(bound,meta) in arms.items():
        records=[]
        for q,(_,seed,anchor) in enumerate(pairs):
            for m in [2,8,32,128]:
                valid=overlaps[q]>=m
                valid[[seed,anchor]]=False
                if valid.sum()<10:
                    continue
                exact_ids=np.flatnonzero(valid)
                top=exact_ids[np.argsort(-scores[q,exact_ids],kind="stable")[:10]]
                threshold=scores[q,top[-1]]
                candidates=degree>=m
                candidates[[seed,anchor]]=False
                n=scans=pruned=exact=r_pruned=0
                for j in range(REGIONS):
                    ids=np.flatnonzero((labels==j)&candidates)
                    if not len(ids):
                        continue
                    n+=len(ids)
                    if np.max(scores[q,ids])+EPS<threshold:
                        exact+=len(ids)
                    exceeds=np.flatnonzero(bound[q,ids]+EPS>=threshold)
                    if len(exceeds):
                        scans+=int(exceeds[0])+1
                    else:
                        scans+=len(ids)
                        pruned+=len(ids)
                        r_pruned+=1
                        assert not np.any(labels[top]==j)
                assert pruned<=exact and pruned<=scans<=n
                records.append(dict(q=q,m=m,rows=n,pruned_rows=pruned,pruned_regions=r_pruned,
                                    exact_max_rows=exact,short_circuit_scans=scans))
        by_arm[str(bits)]={"layout":meta,"by_threshold":aggregate(records,meta,reference["by_threshold"])}
    report={"source":"movielens.json and cosine-bounds.json, identical MovieLens 256 templates / 32 regions / 899 cases with >=10 valid results",
            "operator":"symmetric per-coordinate scalar quantization, trained exclusively from the fixed full catalog; integer q_i = round(x_i/scale_i), clamp to ±7/±127, catalog-wide scales float32. x and q unit-norm in float64. Store each exact reconstruction-error L2 as float32 rounded upward. Cauchy-Schwarz bounds true cosine by dot(q,x_hat)+residual_norm. 4-bit packed two signed nibbles per byte and decoded for equality check; 8-bit int8. No new quantization technique is claimed.",
            "test":"Give final tenth legal cosine before any work. Same candidate set in each arm (degree >=m, seed and anchor excluded). A region prunes only when each member's certified bound is strictly below that threshold. 1e-10 rounding guard on bound and on comparison; verify every query-to-catalog score below its bound and every region retains every exact top10 member. Compare exact-only best possible geometric pruning with cosine-bounds.json.",
            "bytes":"Full scan reads one packed code and one 4-byte residual per candidate. Alternative scan consumes ascending movie-ID rows in each region and stops examining that region at first row whose upper bound prevents pruning. It uses the same advance knowledge of the final threshold; every successfully pruned region reads all its candidate codes and norms. Logical bytes; no assumed cache line, execution time, inter-query reuse or storage traffic. Fractions relative to full candidate scans of 384 × 4 bytes; persistent global 384-float scale table specified separately and optional one fetch per query. Excludes vector of the query, movie IDs, degree lookup, cluster directory and eligibility checking.",
            "limitation":"Computes all bound scores for independent auditing; short-circuit read ledger replays exactly the declared access order. Actual threshold development, return on relation-edge visits, ranking runtime, streaming efficiency and index update costs remain unmeasured.",
            "arms":by_arm}
    args.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
