"""Attempt actual full-resident IMI residual PQ, including all billion output IDs."""
from pathlib import Path
import json, time, traceback
import numpy as np
import cupy as cp

root = Path('/data/bigann1b-gate')
folders = [root/'imi-runs', Path.home()/'bigann1b-imi-runs']
try:
    before = cp.cuda.runtime.memGetInfo()
    counts = np.load(root/'imi-layout.npz')['counts']
    starts = [np.cumsum(counts[d::2])-counts[d::2] for d in range(2)]
    gpu_counts = cp.asarray(counts,dtype='u4')
    gpu_starts = [cp.asarray(a,dtype='u4') for a in starts]
    coarse = cp.asarray(np.load(root/'imi-centers.npz')['centers'])
    coarse_norm = (coarse**2).sum(2)
    pq = cp.asarray(np.load(root/'residual-filter-subcenters.npy'))
    codes = [cp.asarray(np.memmap(p/'residual-filter.bin','u1','r').reshape(-1,4)) for p in folders]
    ids = [cp.asarray(np.memmap(p/'ids.bin','<u4','r')) for p in folders]
    queries = np.memmap(root/'query.bin','u1','r',offset=8,shape=(10000,128))
    gt = np.memmap(root/'gt.bin','<u4','r',offset=8,shape=(10000,100))
    cp.cuda.Stream.null.synchronize()
    (root/'resident-residual-memory.json').write_text(json.dumps(dict(before=before,after_load=cp.cuda.runtime.memGetInfo(),code_bytes=sum(a.nbytes for a in codes),id_bytes=sum(a.nbytes for a in ids))))
    predictions = np.empty((10000,10),dtype='u4')
    for i,query in enumerate(queries):
        q = cp.asarray(query,dtype='f4')
        d = [coarse_norm[j]-2*coarse[j]@q[j*64:j*64+64] for j in range(2)]
        scores = (d[0][:,None]+d[1][None,:]).ravel()
        cutoff = cp.partition(scores,316)[316]
        cells = cp.concatenate((cp.flatnonzero(scores<cutoff),cp.flatnonzero(scores==cutoff)))[:317].get()
        del scores, cutoff
        cp.get_default_memory_pool().free_all_blocks()
        best_ids = []; best_dist = []
        for cell in cells:
            disk = int(cell%2)
            start = int(starts[disk][cell//2]); n = int(counts[cell])
            if not n: continue
            residual = q-cp.concatenate((coarse[0,cell//1024],coarse[1,cell%1024]))
            table = ((pq-residual.reshape(8,1,16))**2).sum(2)
            for offset in range(0,n,16384):
                size = min(16384,n-offset)
                code = codes[disk][start+offset:start+offset+size]
                dist = cp.zeros(size,dtype='f4')
                for j in range(8):
                    dist += table[j,(code[:,j//2]>>(4*(j%2)))&15]
                selected = cp.argpartition(dist,min(9,size-1))[:min(10,size)].copy()
                best_dist.append(dist[selected])
                best_ids.append(ids[disk][start+offset+selected])
                del dist, selected
            del table, residual
            cp.get_default_memory_pool().free_all_blocks()
        distances = cp.concatenate(best_dist); candidates = cp.concatenate(best_ids)
        predictions[i] = candidates[cp.lexsort(cp.stack((candidates,distances.astype("f8"))))[:10]].get()
        del distances, candidates, best_ids, best_dist
        cp.get_default_memory_pool().free_all_blocks()
        if i%200==199:
            hits = sum(np.isin(p,g[:10]).sum() for p,g in zip(predictions[:i+1],gt))
            print(i+1,hits/(10*(i+1)),flush=True)
    np.save(root/'resident-residual-predictions.npy',predictions)
except BaseException:
    (root/'resident-residual.error').write_text(traceback.format_exc())
    raise
