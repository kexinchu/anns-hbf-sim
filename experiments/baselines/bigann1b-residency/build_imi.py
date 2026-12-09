"""Create sorted, resumable runs for a shared two-device inverted multi-index."""
from pathlib import Path
import json, os
import numpy as np
import cupy as cp
import faiss

root = Path('/data/bigann1b-gate')
shards = [root/'imi-runs', Path.home()/'bigann1b-imi-runs']
for shard in shards:
    shard.mkdir(exist_ok=True)
base = np.memmap(root/'base.bin', 'u1', 'r', offset=8, shape=(10**9,128))
faiss.omp_set_num_threads(6)
model = root/'imi-centers.npz'
if not model.exists():
    sample_ids = np.sort(np.random.default_rng(883).choice(len(base), 262144, replace=False))
    train = base[sample_ids].astype('f4')
    centers = []
    for start in (0,64):
        clustering = faiss.Kmeans(64,1024,niter=20,seed=196)
        clustering.train(np.ascontiguousarray(train[:,start:start+64]))
        centers.append(clustering.centroids.copy())
    np.savez(root/'imi-centers.tmp.npz', centers=centers)
    os.replace(root/'imi-centers.tmp.npz', model)
centers = cp.asarray(np.load(model)['centers'])
norm = cp.sum(centers**2,axis=2)
run_size = 4000000
for run,lo in enumerate(range(0,len(base),run_size)):
    shard = shards[run%2]
    target = shard/f'run-{run:03d}'
    if target.with_suffix('.done').exists():
        continue
    data = np.array(base[lo:lo+run_size])
    cells = np.empty(len(data),'u4')
    for offset in range(0,len(data),8192):
        v = cp.asarray(data[offset:offset+8192],dtype='f4')
        labels = [cp.argmin(norm[j]-2*v[:,j*64:j*64+64]@centers[j].T,axis=1) for j in (0,1)]
        cells[offset:offset+len(v)] = (labels[0]*1024+labels[1]).get()
    order = np.argsort(cells,kind='stable')
    counts = np.bincount(cells,minlength=1024**2)
    np.cumsum(counts,dtype='u4').tofile(target.with_suffix('.ends'))
    (lo+order).astype('u4').tofile(target.with_suffix('.ids'))
    data[order].tofile(target.with_suffix('.vectors'))
    target.with_suffix('.done').touch()
    print(run,lo+len(data),flush=True)
