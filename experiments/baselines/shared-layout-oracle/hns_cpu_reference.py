"""Time a warm native FAISS search as a reference for a serial CPU + HBF model."""
from pathlib import Path
import time
import json
import faiss
import numpy as np

root = Path(__file__).resolve().parents[2] / 'Ideas/filtered-ann-geometric-predicate-screen-2026-11-04/data'
faiss.omp_set_num_threads(1)
index = faiss.read_index(str(root / 'hnsw.index'))
index.hnsw.efSearch = 32
queries = np.unique(np.load(root / 'cases.npz')['q'],axis=0)
for q in queries:
    index.search(q[None],10)
rng=np.random.default_rng(17)
measurements=[]
for _ in range(21):
    order=rng.permutation(np.tile(np.arange(len(queries)),32))
    start=time.perf_counter_ns()
    for i in order:
        index.search(queries[i:i+1],10)
    measurements.append((time.perf_counter_ns()-start)/len(order)/1000)
print(json.dumps(dict(median_mean_us=float(np.median(measurements)),
                      block_quartiles_us=np.quantile(measurements,[.25,.75]).tolist(),
                      queries=len(queries),cpu_threads=1)))
