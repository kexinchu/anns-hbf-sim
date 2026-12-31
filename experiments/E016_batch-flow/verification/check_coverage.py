"""Check live-routing membership directly from posting IDs without using gt_final.npz."""
from collections import defaultdict
import csv
import sys
import numpy as np
from check_gpu import E, SP, load_run, npz, worksets

if "--edge" in sys.argv:
    from check_edge import EDGE,groups as worksets
    t,d,_=load_run(EDGE)
    path=E/"analysis/edge-coverage.csv"
else:
    t,d,_=load_run()
    path=E/"analysis/coverage.csv"
saved=npz(SP/"staged/p35.npz")
toc=npz(SP/"directory.npz")
ids=np.memmap(SP/"posting_ids.i32","<i4",mode="r")
offsets=toc["record_offsets"]
gt=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
# Rebuild GT posting owners directly from the full 82.5M references.
wanted=np.zeros(30000000,bool)
wanted[gt]=True
by_id=defaultdict(set)
for j in range(0,len(ids),1<<20):
    i=j+np.flatnonzero(wanted[ids[j:j+(1<<20)]])
    for vid,h in zip(ids[i],np.searchsorted(offsets,i,side="right")-1):
        by_id[int(vid)].add(int(h))
resident=toc["heads"]
assert not set(map(int,resident))&by_id.keys()
head_count=toc["counts"]
qrows=np.cumsum(np.r_[0,d["b"].astype(int)])
with path.open() as f:
    expected={(int(r["b"]),int(r["split"])):r for r in csv.DictReader(f)}
nrows=len(expected)
def cover(q,rank,active):
    lead=set(resident[rank[:10]])
    selected=set(rank[active])
    return np.array([v in lead or not selected.isdisjoint(by_id[int(v)]) for v in gt[q]])
for b,split,ix in worksets(d):
    a=c=changed=active_rows=0
    for i in ix.ravel():
        start=int(d["lo"][i])
        for j in range(int(d["b"][i])):
            q=start+j
            r=q+int(d["rep"][i])*1024
            k=qrows[i]+j
            f=cover(q,saved["selected_heads"][r],saved["active"][r])
            h=t["live_heads"][k]
            m=t["live_active"][k]
            hcov=cover(q,h,m)
            a+=f.sum()
            c+=hcov.sum()
            changed+=int((hcov!=f).any())
            active_rows+=head_count[h[m]].sum()
    row=expected.pop((b,split))
    assert a==19470 and c/20480==float(row["live_coverage"])
    assert changed==int(row["queries_with_changed_gt_coverage"])
    assert active_rows/2048==float(row["live_records"])
    assert d["records"][ix].sum()/2048==float(row["fixed_records"])
assert not expected
print("All",nrows,"live coverage and count rows matched direct posting IDs plus top-10 resident heads.")
