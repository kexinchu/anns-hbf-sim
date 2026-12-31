"""Summarize page prediction churn and isolate batches with identical unfrozen answers."""
import argparse
import csv
import json
import numpy as np

from workload import OUT, load


def hints(b):
    rows=[]
    for chunk in (480,240,120,60):
        for policy in ("early","half","last","code_only"):
            d=load(b,chunk,policy)
            q=d["candidate_hints"].sum(0)/1024
            rows.append(dict(b=b,lists_per_chunk=chunk,policy=policy,
                             peak_gib=d["peak_gib"],max_slot_pages=d["budget_pages"],
                             scan_sw_gpu_ms=d["scan_ms"].sum(1).mean(),
                             address_publish_ms=d["planning_ms"].sum(1).mean(),
                             final_cold_page_map_ms=d["code_planning_ms"].mean(),
                             **dict(zip(d["hint_fields"],q))))
    with (OUT/f"b{b}.candidate_churn.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stable(b):
    agreement=np.ones(1024,dtype=bool)
    for c in (480,240,120,60):
        with np.load(OUT/f"b{b}.c{c}.verification_rows.npz") as f:
            agreement &= f["short_set"] & f["final_set"] & f["top10_order"]
    keep=np.where(agreement.reshape(-1,b).all(1))[0].astype("i4")
    assert len(keep)
    np.save(OUT/f"stable_b{b}.npy",keep)
    hits=[]
    for c in (480,240,120,60):
        with np.load(OUT/f"b{b}.c{c}.verification_rows.npz") as f:
            hits.append(int(f["hits"].reshape(-1,b)[keep].sum()))
    assert all(i==hits[0] for i in hits)
    info=dict(batch=b,stable_queries_individual=int(agreement.sum()),
              kept_batches=len(keep),kept_queries=b*len(keep),hits=hits[0],
              recall=hits[0]/(b*len(keep)*10),
              original_queries=1024,
              inclusion="each query in retained batches matches frozen shortlist set, DP4A Top-256 set and ordered exact Top-10 across all four measured chunk sizes without frozen ID substitution")
    (OUT/f"stable_b{b}.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--b",type=int,default=4)
    parser.add_argument("--only",choices=("stable","hints"))
    args=parser.parse_args()
    if args.only!="stable":hints(args.b)
    if args.only!="hints":stable(args.b)
