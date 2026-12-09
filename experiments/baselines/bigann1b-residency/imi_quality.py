"""Estimate probe budgets on tuning queries for exact reranking of entire IMI cells."""
from pathlib import Path
import numpy as np
import cupy as cp
import time, os, json
root = Path('/data/bigann1b-gate')
while not (root/'merge.exit').exists():
    time.sleep(10)
assert (root/'merge.exit').read_text().strip()=='0'
layout=np.load(root/'imi-layout.npz')
counts=layout['counts']
offsets=layout['offsets']
base=np.memmap(root/'base.bin','u1','r',offset=8,shape=(10**9,128))
query=np.memmap(root/'query.bin','u1','r',offset=8,shape=(10000,128))
gt=np.memmap(root/'gt.bin','<u4','r',offset=8,shape=(10000,100))
files=[root/'imi-runs/cells.bin',Path.home()/'bigann1b-imi-runs/cells.bin']
record=np.dtype([('id','<u4'),('v','u1',128)])
rng=np.random.default_rng(3648)
for cell in rng.choice(np.flatnonzero(counts),size=512,replace=False):
    disk=int(cell%2)
    with files[disk].open('rb') as handle:
        handle.seek(int(offsets[cell])*4096)
        row=np.fromfile(handle,record,count=min(8,int(counts[cell])))
    assert np.array_equal(base[row['id']],row['v'])
centers=cp.asarray(np.load(root/'imi-centers.npz')['centers'])
norm=(centers**2).sum(2)
def distances(v):
    return [norm[j]-2*v[:,j*64:j*64+64]@centers[j].T for j in (0,1)]
ranks=[]
for lo in range(0,2000,16):
    z=cp.asarray(query[lo:lo+16],dtype='f4')
    neigh=cp.asarray(base[gt[lo:lo+16,:10]].reshape(-1,128),dtype='f4')
    cells=[cp.argmin(d,axis=1).reshape(-1,10) for d in distances(neigh)]
    left,right=distances(z)
    score=(left[:,:,None]+right[:,None,:]).reshape(len(z),-1)
    target=cells[0]*1024+cells[1]
    # Deterministic increasing cell id on tied route score.
    idx=cp.arange(score.shape[1])
    batch=[]
    for i in range(10):
        s=score[cp.arange(len(z)),target[:,i],None]
        batch.append((1+((score<s)|((score==s)&(idx<target[:,i,None]))).sum(1)).get())
    ranks.extend(np.stack(batch,axis=1))
ranks=np.array(ranks)
np.save(root/'imi-tune-gt-cell-ranks.npy',ranks)
print(json.dumps({'tuning_queries':len(ranks),'probe_quantiles':np.quantile(ranks,[.90,.95,.96,.975,.99],method='higher').tolist(),'layout_sample_verified':512}),flush=True)
