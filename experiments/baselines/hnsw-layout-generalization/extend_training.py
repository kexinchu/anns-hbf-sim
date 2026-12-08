"""Extend training only while preserving the frozen validation and test queries."""
from pathlib import Path
import ast
import heapq
import json
import faiss
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
faiss.omp_set_num_threads(1)
base=np.load(DATA/'base.npy',mmap_mode='r')
index=faiss.read_index(str(DATA/'sift_hnsw_m16.index'))
graph=index.hnsw
neighbors=faiss.vector_to_array(graph.neighbors)
offsets=faiss.vector_to_array(graph.offsets).astype(np.int64)
levels=faiss.vector_to_array(graph.cum_nneighbor_per_level)
adjacency=np.load(DATA/'adjacency.npy',mmap_mode='r')
# Reuse the audited trace functions without re-running build or split preparation.
source=ast.parse((ROOT/'prepare_sift.py').read_text())
functions=ast.Module(body=[n for n in source.body if isinstance(n,ast.FunctionDef)],type_ignores=[])
exec(compile(functions,'prepare_sift.py','exec'),globals())
with h5py.File(DATA/'sift-128-euclidean.hdf5','r') as f:
    queries=np.asarray(f['test'],dtype=np.float32)
    truth=np.asarray(f['neighbors'][:,:10])
original=np.load(DATA/'train_query_ids.npy')
excluded=set(np.concatenate([original,np.load(DATA/'validation_query_ids.npy'),np.load(DATA/'test_query_ids.npy')]).tolist())
remaining=np.asarray([i for i in range(len(queries)) if i not in excluded])
rng=np.random.default_rng(43109)
ids=np.concatenate([original,rng.permutation(remaining)[:3072]])
np.save(DATA/'train4096_query_ids.npy',ids)
np.save(DATA/'train4096_queries.npy',queries[ids])
traces=json.loads((ROOT/'train_trace.json').read_text())
parents=json.loads((ROOT/'train_parents.json').read_text())
answers=np.load(DATA/'train_answers.npy').tolist()
for qi in ids[len(original):]:
    waves,p,ans=trace(queries[qi],64)
    traces.append(waves);parents.append(p);answers.append(ans)
(ROOT/'train4096_trace.json').write_text(json.dumps(traces))
upper=np.load(DATA/'upper_node_mask.npy')
io=[[[v for v in wave if not upper[v]] for wave in query] for query in traces]
(ROOT/'train4096_io_trace.json').write_text(json.dumps(io))
(ROOT/'train4096_parents.json').write_text(json.dumps(parents))
np.save(DATA/'train4096_answers.npy',answers)
assert len(set(map(bytes,queries[ids])))==len(ids)
for split in ('validation','test'):
    assert not set(map(bytes,queries[ids])) & set(map(bytes,np.load(DATA/f'{split}_queries.npy')))
result=dict(queries=len(ids),recall10=float(np.mean([len(set(a)&set(b))/10 for a,b in zip(answers,truth[ids])])),
            original_train1024_prefix_preserved=True,validation_test_content_disjoint=True)
(ROOT/'train4096_metadata.json').write_text(json.dumps(result,indent=2))
print(result)
