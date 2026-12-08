"""Generate a fresh confirmation split excluded from all earlier fitting and tests."""
from pathlib import Path
import ast
import heapq
import json
import faiss
import h5py
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent/'hnsw-layout-generalization'
DATA=ROOT/'data'
faiss.omp_set_num_threads(1)
base=np.load(DATA/'base.npy',mmap_mode='r')
index=faiss.read_index(str(DATA/'sift_hnsw_m16.index'))
graph=index.hnsw
neighbors=faiss.vector_to_array(graph.neighbors)
offsets=faiss.vector_to_array(graph.offsets).astype(np.int64)
levels=faiss.vector_to_array(graph.cum_nneighbor_per_level)
adjacency=np.load(DATA/'adjacency.npy',mmap_mode='r')
source=ast.parse((ROOT/'prepare_sift.py').read_text())
functions=ast.Module(body=[n for n in source.body if isinstance(n,ast.FunctionDef)],type_ignores=[])
exec(compile(functions,'prepare_sift.py','exec'),globals())
with h5py.File(DATA/'sift-128-euclidean.hdf5','r') as handle:
    queries=np.asarray(handle['test'],dtype=np.float32)
    truth=np.asarray(handle['neighbors'][:,:10])
excluded=set()
for name in ['train4096','validation','test']:
    excluded.update(np.load(DATA/f'{name}_query_ids.npy').tolist())
ids=np.random.default_rng(20261115).permutation([i for i in range(len(queries)) if i not in excluded])[:1024]
assert not set(ids)&excluded
excluded_content=set(map(bytes,queries[list(excluded)]))
assert not set(map(bytes,queries[ids]))&excluded_content
upper=np.load(DATA/'upper_node_mask.npy')
traces=[];parents=[];answers=[]
for qi in ids:
    waves,p,ans=trace(queries[qi],64)
    traces.append([[v for v in w if not upper[v]] for w in waves])
    parents.append(p);answers.append(ans)
index.hnsw.efSearch=64
index.hnsw.search_bounded_queue=False
_,native=index.search(queries[ids],10)
assert all(set(a)==set(b) for a,b in zip(answers,native))
np.save(OUT/'confirm_query_ids.npy',ids)
(OUT/'confirm_trace.json').write_text(json.dumps(traces))
(OUT/'confirm_parents.json').write_text(json.dumps(parents))
metadata=dict(n_queries=len(ids),seed=20261115,excluded_splits=['train4096','validation','test'],
              content_disjoint=True,native_answer_set_agreement=1.0,
              recall10=float(np.mean([len(set(a)&set(b))/10 for a,b in zip(answers,truth[ids])])))
(OUT/'confirm_metadata.json').write_text(json.dumps(metadata,indent=2))
print(metadata)
