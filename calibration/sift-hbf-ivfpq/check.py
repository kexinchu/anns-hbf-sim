"""Rebuild every returned page from native Faiss/fvecs and verify the official neighbors."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import faiss
import numpy as np

from prepare import DATA, FIRST, HERE, M, PAGE, ROOT, SCRATCH, digest, lists, vecs

sys.path.insert(0,str(ROOT/"tests"))
from hbf_ftl_address_layout import decode


def squared(rows,q):
    difference=rows.astype(np.int32)-q.astype(np.int32)
    return np.einsum("ij,ij->i",difference,difference,dtype=np.int64)


def check(args):
    stats=json.loads((args.out/"result.json").read_text())
    faiss.omp_set_num_threads(2)
    idx=faiss.read_index(str(args.scratch/"sift-IVF1024-PQ16x8.faiss"))
    idx.use_precomputed_table=-1
    vectors=vecs(args.data/"sift_base.fvecs",128,"<f4")
    queries=vecs(args.data/"sift_query.fvecs",128,"<f4")[:4]
    truth=vecs(args.data/"sift_groundtruth.ivecs",100,"<i4")
    by_query=[]
    cell_hash={}
    vector_hash={}
    counts=np.array([idx.invlists.list_size(c) for c in range(idx.nlist)])
    first=np.r_[0,np.cumsum((counts*(M+8)+PAGE-1)//PAGE)]
    reencoded={}
    for qid,q in enumerate(queries):
        # Independently stream all one million original FP32 descriptors, retaining 101 smallest distances.
        best=np.array([],dtype=np.int64)
        for offset in range(0,len(vectors),16384):
            d=squared(vectors[offset:offset+16384],q)
            best=np.sort(np.r_[best,np.partition(d,100)[:101]])[:101]
        assert np.array_equal(best[:100],np.sort(squared(vectors[truth[qid]],q)))
        assert best[9]<best[10]
        query=np.ascontiguousarray(q[None,:])
        cells=idx.quantizer.search(query,8)[1][0]
        expected_lists=set()
        for c in cells:
            if c not in reencoded:
                nodes,codes=lists(idx,int(c))
                original=np.ascontiguousarray(vectors[nodes])
                assignments=np.full(len(nodes),c,dtype=np.int64)
                assert np.array_equal(idx.quantizer.search(original,1)[1][:,0],assignments)
                recoded=np.empty_like(codes)
                idx.encode_vectors(len(nodes),faiss.swig_ptr(original),faiss.swig_ptr(assignments),faiss.swig_ptr(recoded))
                assert np.array_equal(codes,recoded)
                logical=recoded.tobytes()+nodes.astype("<i8").tobytes()
                logical+=bytes(-len(logical)%PAGE)
                for k,pos in enumerate(range(0,len(logical),PAGE)):
                    cell_hash[int(first[c]+k)]=hashlib.sha256(logical[pos:pos+PAGE]).hexdigest()
                reencoded[c]=len(nodes)
            expected_lists.update(range(first[c],first[c+1]))
        shortlist=idx.search(query,256)[1][0]
        exact=squared(vectors[shortlist],q)
        ids=shortlist[np.lexsort((shortlist,exact))[:10]]
        vec_pages=set(map(int,shortlist//8))
        for p in vec_pages:
            vector_hash[p]=hashlib.sha256(vectors[p*8:p*8+8].tobytes()).hexdigest()
        by_query.append((cells.tolist(),shortlist.tolist(),ids.tolist(),expected_lists,vec_pages))
    audit={}
    matched_routes={}
    for tag in stats["cases"]:
        run=json.loads((args.out/(tag+".json")).read_text())
        start=FIRST[run["layout"]]
        assert digest(args.out/run["ledger"])==run["ledger_sha256"]
        visits=defaultdict(list)
        clocks={}
        list_routes={}
        with gzip.open(args.out/run["ledger"],"rt") as stream:
            for row in csv.DictReader(stream,delimiter="\t"):
                key=int(row["query"]),row["stage"]
                page=int(row["page"])
                expected=vector_hash[page] if key[1]=="vector" else cell_hash[page-start]
                assert row["sha256"]==expected
                visits[key].append(page if key[1]=="vector" else page-start)
                if key[1]=="list":
                    list_routes[key[0],page-start]=(row["sha256"],decode(page)[:3])
                times=int(row["offered_ps"]),int(row["group_done_ps"])
                assert clocks.setdefault(key,times)==times
        clock=0
        n_pages=0
        for case in run["cases"]:
            qid=case["qid"]
            cells,shortlist,answer,ls,vs=by_query[qid]
            assert (case["cells"],case["ordered_frontier"],case["reranked_top10"])==(cells,shortlist,answer)
            assert case["exact_rerank_hits"]==int(np.isin(answer,truth[qid,:10]).sum())
            assert case["begin_ps"]==clock
            for stage,needed in (("list",ls),("vector",vs)):
                actual=visits.pop((qid,stage))
                assert len(actual)==len(needed) and set(actual)==needed
                begin,end=clocks.pop((qid,stage))
                assert begin==clock and end>begin
                n_pages+=len(actual);clock=end
            assert clock==case["end_ps"]
        assert not visits and not clocks
        if run["layout"] in ("append","lane-matched"):
            assert matched_routes.setdefault(run["threshold"],list_routes)==list_routes
        assert digest(args.out/run["migration_log"])==run["migration_log_sha256"]
        with gzip.open(args.out/run["migration_log"],"rt") as log:
            commits=Counter(r["domain"] for r in csv.DictReader(log,delimiter="\t"))
        assert commits==run["commits"] and sum(commits.values())==run["maintenance"]["refreshes"]
        audit[tag]=dict(checked_page_returns=n_pages,native_ordered_256_matches=4,reranked_ordered_top10_matches=4)
    assert all(f"{layout}-x{x}" in audit for layout in FIRST for x in (0,262))
    return dict(cases=audit,official_top100_distances_match_full_scan=[True]*4,
                verified_same_list_content_channel_die_bank_in_append_and_lane_matched=True,
                official_k10_boundary_strict=[True]*4,distinct_native_lists_reencoded=len(reencoded),
                coarse_assignments_recomputed_and_native_entries_reencoded=sum(reencoded.values()),
                distinct_list_pages_verified=len(cell_hash),
                distinct_vector_pages_verified=len(vector_hash),total_verified_returns=sum(c["checked_page_returns"] for c in audit.values()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--scratch",type=Path,default=SCRATCH)
    cli.add_argument("--out",type=Path,default=HERE)
    args=cli.parse_args()
    audit=check(args)
    (args.out/"independent.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit))
