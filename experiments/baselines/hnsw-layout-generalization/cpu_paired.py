"""Interleaved warm host-memory CPU reference for physically reordered HNSW."""
from pathlib import Path
import json
import time
import faiss
import numpy as np

root=Path(__file__).resolve().parent
faiss.omp_set_num_threads(1)
names=['original','gorder','frontier']
queries=np.load(root/'data/test_queries.npy')
expected=np.load(root/'data/test_answers.npy')
indexes={};permutations={};measurements={};quality={}
truth=np.load(root/'data/test_groundtruth.npy')
for name in names:
    idx=faiss.read_index(str(root/'data/sift_hnsw_m16.index'))
    idx.hnsw.efSearch=64;idx.hnsw.search_bounded_queue=False
    perm=np.arange(idx.ntotal)
    if name!='original':
        pages=np.load(root/f'layouts/{name}.npy')
        perm=np.argsort(pages,kind='stable').astype(np.int64)
        idx.permute_entries(perm)
    _,found=idx.search(queries,10)
    quality[name]=dict(answer_set_agreement=float(np.mean([set(perm[a])==set(b) for a,b in zip(found,expected)])),recall10=float(np.mean([len(set(perm[a])&set(b))/10 for a,b in zip(found,truth)])))
    indexes[name]=idx;permutations[name]=perm
    measurements[name]=np.empty((7,len(queries)))
rng=np.random.default_rng(91823)
for repeat in range(7):
    for block in rng.permutation(16):
        chosen=np.arange(block*64,(block+1)*64)
        for name in rng.permutation(names):
            idx=indexes[name]
            for qi in chosen:
                t=time.perf_counter_ns()
                idx.search(queries[qi:qi+1],10)
                measurements[name][repeat,qi]=(time.perf_counter_ns()-t)/1000
result={}
for name,samples in measurements.items():
    med=np.median(samples,axis=0)
    result[name]=dict(mean_us=float(med.mean()),p50_us=float(np.median(med)),p95_us=float(np.quantile(med,.95)),repeat_means_us=samples.mean(axis=1).tolist(),quality=quality[name])
    np.save(root/f'cpu_paired_{name}_us.npy',med)
result['protocol']=dict(threads=1,queries=1024,repeats=7,blocks=16,semantics='warm host-memory vectors and HNSW graph; native physically permuted index; query batches of1; randomized64query blocks across methods; IDs remapped; ID tie-breaking may change traversal, measured quality reported')
(root/'cpu_paired.json').write_text(json.dumps(result,indent=2))
print(result)
