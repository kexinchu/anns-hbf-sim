"""Warm native FAISS per-query latency and optional physical permutation comparison."""
from pathlib import Path
import argparse
import json
import time
import faiss
import numpy as np

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--layout',type=Path)
args=parser.parse_args()
faiss.omp_set_num_threads(1)
index=faiss.read_index(str(root/'data/sift_hnsw_m16.index'))
index.hnsw.efSearch=64
index.hnsw.search_bounded_queue=False
queries=np.load(root/'data/test_queries.npy')
expected=np.load(root/'data/test_answers.npy')
if args.layout:
    pages=np.load(args.layout)
    permutation=np.argsort(pages,kind='stable').astype(np.int64)
    index.permute_entries(permutation)
else:permutation=np.arange(index.ntotal)
# All data, graph, and query inputs are host memory resident for this reference.
index.search(queries,10)
samples=np.empty((9,len(queries)))
rng=np.random.default_rng(42)
for trial in range(len(samples)):
    for qi in rng.permutation(len(queries)):
        start=time.perf_counter_ns()
        _,labels=index.search(queries[qi:qi+1],10)
        samples[trial,qi]=(time.perf_counter_ns()-start)/1000
        assert set(permutation[labels[0]])==set(expected[qi])
medians=np.median(samples,axis=0)
name=args.layout.stem if args.layout else 'original'
np.save(root/f'cpu_{name}_per_query_us.npy',medians)
result=dict(method=name,queries=len(queries),threads=1,repetitions=len(samples),
            mean_us=float(medians.mean()),p50_us=float(np.median(medians)),p95_us=float(np.quantile(medians,.95)),
            min_repeat_mean_us=float(samples.mean(axis=1).min()),max_repeat_mean_us=float(samples.mean(axis=1).max()),
            semantics='warm host-memory native FAISS search, one query per call; includes Python call overhead; upper graph and all vectors resident',
            recall_preserved=True)
(root/f'cpu_{name}.json').write_text(json.dumps(result,indent=2))
print(result)
