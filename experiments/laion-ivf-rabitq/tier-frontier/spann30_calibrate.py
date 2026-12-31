"""Choose useful probe depths from the disjoint 256 calibration queries before timed search.

Head search is exhaustive for this diagnostic only. Final search walks the head
graph, applies the real posting cap, and computes exact distances on the GPU.
"""
from pathlib import Path
import numpy as np

ROOT=Path("build/tier30/spann")
CAL=ROOT/"validation"
q=np.load("build/laion-ivf/data/query.npy")[128:384]
truth=np.load("build/laion-ivf/scale/data/30m.gt.npy")[:256]
ranks=CAL/"calibration_head_routes.npz"
if not ranks.exists():
    with (ROOT/"index/SPTAGHeadVectors.bin").open("rb") as handle:
        h,d=np.fromfile(handle,"<i4",2)
        head=np.fromfile(handle,"<f4").reshape(h,d)
    norm=(head*head).sum(1)
    ir=[];dr=[]
    for start in range(0,len(q),32):
        batch=q[start:start+32]
        sd=np.sum(batch*batch,axis=1)[:,None]+norm[None,:]-2*(batch@head.T)
        ids=np.argpartition(sd,511,axis=1)[:,:512]
        ds=np.take_along_axis(sd,ids,axis=1)
        order=np.argsort(ds,axis=1)
        ir.append(np.take_along_axis(ids,order,axis=1))
        dr.append(np.take_along_axis(ds,order,axis=1))
    np.savez(ranks,rank=np.concatenate(ir),dist=np.concatenate(dr))
file=CAL/"gt_membership.npz"
if file.exists():
    x=np.load(file); routes=np.load(ranks)
    ids,idx=np.unique(x['ids'],return_index=True)
    j=np.searchsorted(ids,truth)
    np.testing.assert_array_equal(ids[j],truth)
    member=x['heads'][idx[j]]
    rank,dist=routes['rank'],routes['dist']
    headids=np.load(ROOT/"heads.npy")
    root_scores=dist[:,:1]*1.8
    valid=(dist<=root_scores)|(root_scores<=.1)
    for nprobe in [1,2,4,6,8,10,12,16,20,24,28,32,36,40,48,56,64,72,80,96,128,160,192,256,384,512]:
        probed=np.where(valid[:,:nprobe],rank[:,:nprobe],-2)
        hits=(member[:,:,:,None]==probed[:,None,None,:]).any((2,3))
        inhead=(truth[:,:,None]==headids[rank[:,:10]][:,None,:]).any(2)
        print(nprobe,round(np.mean(hits|inhead),6))
