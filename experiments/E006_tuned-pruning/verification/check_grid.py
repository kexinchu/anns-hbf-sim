"""Independent calibration and held-out grid check with direct threshold masks."""
from pathlib import Path
import hashlib
import json
import numpy as np

E=Path("experiments/E006_tuned-pruning")
R=E/"results/grid-001/raw"
P=Path("build/tier30/spann")
D=Path("build/laion-ivf")
M=json.loads((R.parent/"run.json").read_text())
assert M["exit_code"]==0
for k,v in M["source_versions"].items():
    if Path(k).is_file():
        assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==v
for k,v in json.loads((R/"manifest.json").read_text()).items():
    if Path(k).is_file():
        with open(k,"rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==v["sha256"]
d=np.load(P/"directory.npz")
membership=np.load(P/"validation/gt_final.npz")
sizes=np.diff(d["offsets"])
vectors=np.memmap(P/"index/SPTAGHeadVectors.bin","<f4","r",offset=8).reshape(-1,512)
gt=np.load(D/"scale/data/30m.gt.npy")
cfg=json.loads((E/"configs/grid.json").read_text())
valid_ratios=np.r_[np.arange(1000,2001)/1000, np.arange(2025,4001,25)/1000, np.arange(41,101)/10, 10000.]
def check(which, query, heads, targets):
    g=dict(np.load(R/(which+".npz")))
    np.testing.assert_allclose(g["ratios"],valid_ratios,atol=1e-10,rtol=0)
    assert np.array_equal(g["depths"],np.arange(1,65))
    n=len(query)
    distance=np.array([np.sum((vectors[row].astype(float)-x)**2,axis=1) for row,x in zip(heads,query)],dtype="f4")
    index=np.searchsorted(membership["ids"],targets)
    owners=membership["heads"][index].copy()
    owners[membership["ids_that_are_heads"][index]]=-1
    head_hits=(targets[:,:,None]==d["heads"][heads[:,:10]][:,None,:]).any(2)
    on_list=(owners[:,:,:,None]==heads[:,None,None,:]).any(2) & (sizes[heads][:,None,:]>0)
    first=np.where(on_list.any(-1),on_list.argmax(-1)+1,65)
    first[head_hits]=0
    batch_ids=np.arange(n)[:,None]//4
    codes=batch_ids*len(sizes)+heads
    distinct,group=np.unique(codes,return_inverse=True)
    group=group.reshape(heads.shape)
    weights=sizes[distinct%len(sizes)]
    minimum=np.empty(len(distinct),dtype="i4")
    for j,r in enumerate(valid_ratios):
        limit=distance[:,:1]*np.float32(r)
        empty=(distance>limit) & (limit.astype(float)>.1)
        cutoff=np.where(empty.any(1),empty.argmax(1),64)
        kept=np.arange(64)[None,:]<cutoff[:,None]
        minimum.fill(65)
        np.minimum.at(minimum,group,np.where(kept,np.arange(1,65),65))
        pages=np.bincount(minimum,weights=weights,minlength=66).cumsum()[1:65]
        hits=np.bincount(np.where(first<=cutoff[:,None],first,65).ravel(),minlength=66).cumsum()[1:65]
        assert np.array_equal(g["hits"][j],hits) and np.array_equal(g["pages"][j],pages)
    print(which,g["hits"].size,"cells match")
    if which=="heldout":
        points=np.load(R/"points.npz")
        mask=points["learned_mask"]
        covered=head_hits | (on_list & mask[:,None,:]).any(2)
        assert np.array_equal(covered.sum(1),points["learned_hits"])
        use=np.unique(codes[mask])
        count=np.bincount(use//len(sizes),weights=sizes[use%len(sizes)],minlength=n//4)
        assert np.array_equal(count,points["learned_pages"])
        print("frozen",covered.mean(),count.mean()/4)
    for target in ([.953] if which=="calibration" else [.95,covered.mean()]):
        eligible=(g["hits"]>=target*10*n)
        candidates=np.flatnonzero(eligible.ravel())
        idx=min(candidates,key=lambda i:(g["pages"].flat[i],-g["hits"].flat[i],i%64,i//64))
        print("best",target,valid_ratios[idx//64],idx%64+1,g["pages"].flat[idx]/n,g["hits"].flat[idx]/10/n)
q=np.load(D/"data/query.npy")[128:384]
check("calibration",q,np.load(P/"validation/calibration_head_routes.npz")["rank"][:,:64],gt[:256])
q=np.load(D/"graph-v1/query.npy")[:1024]
check("heldout",np.tile(q,(2,1)),np.load(P/"staged/p64.npz")["selected_heads"],np.tile(gt[256:],(2,1)))
points=np.load(R/"points.npz")
rng=np.random.default_rng(7777)
draw=rng.integers(256,size=(5000,256))
pages=points["learned_pages"].reshape(2,-1).mean(0)
for label in ("calibrated","envelope","matched_envelope"):
    other=points[label+"_pages"].reshape(2,-1).mean(0)
    rate=points[label+"_hits"].mean()/10
    ci=np.percentile(1-pages[draw].mean(1)/other[draw].mean(1),[2.5,97.5])
    print(label,rate,other.mean()/4,1-pages.mean()/other.mean(),ci,(pages>other).sum())
