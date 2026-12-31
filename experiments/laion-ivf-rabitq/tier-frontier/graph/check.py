"""Check that the reranked IDs are the closest FP32-expanded FP16 parent vectors."""
import argparse
import json
from pathlib import Path
import numpy as np
from replay import BASE, B, INVALID, software_stages

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", default=1024,type=int)
    parser.add_argument("L",nargs="+",type=int)
    args = parser.parse_args()
    base = np.load("build/laion-ivf/data/base.npy",mmap_mode="r")
    q = np.load("build/laion-ivf/graph-v1/query.npy",mmap_mode="r")
    page = np.memmap(BASE/"graph.f16.pages",dtype="u1",mode="r").reshape(-1,4096)
    rng=np.random.default_rng(938)
    for i in rng.choice(len(base),2048,replace=False):
        record=page[i//3,1284*(i%3):1284*(1+i%3)]
        np.testing.assert_array_equal(record[:1024].view("f2").astype("f4"),base[i])
    summaries=[]
    for L in args.L:
        spans=np.fromfile(BASE/f"L{L}.emulator.spans",dtype="i8").reshape(-1,2)
        cuts=np.fromfile(BASE/f"L{L}.emulator.cuts",dtype="i8").reshape(-1,7)
        _,_,_,records=software_stages(spans,cuts)
        ids=np.fromfile(BASE/f"L{L}.emulator.ids",dtype="u8").reshape(-1,10)
        tied=0; max_gap=0.
        for b,rows in enumerate(records):
            for qi in range(B):
                i=b*B+qi
                nodes=np.unique(rows[:,qi][rows[:,qi]!=INVALID])
                assert len(ids[i])==len(np.unique(ids[i]))==10
                assert np.isin(ids[i],nodes).all()
                vec=base[nodes].astype("f8")-q[i].astype("f8")
                distances=np.einsum("ij,ij->i",vec,vec)
                threshold=np.partition(distances,9)[9]
                gap=distances[np.searchsorted(nodes,ids[i])].max()-threshold
                max_gap=max(max_gap,float(gap))
                tied+=int(gap>0)
        assert max_gap < 3e-6
        summaries.append(dict(L=L,checked=args.n,max_fp64_rerank_distance_gap=max_gap,
                              answers_different_at_roundoff=tied))
    (BASE/"validation.json").write_text(json.dumps(summaries,indent=2)+"\n")
