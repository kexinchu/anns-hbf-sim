"""Build SIFT1M HNSW and freeze disjoint query splits and base-layer traces."""
from pathlib import Path
import hashlib
import heapq
import json
import time
import faiss
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
SOURCE=DATA/'sift-128-euclidean.hdf5'
faiss.omp_set_num_threads(4)
start=time.perf_counter()
with h5py.File(SOURCE,'r') as f:
    base=np.asarray(f['train'],dtype=np.float32)
    query=np.asarray(f['test'],dtype=np.float32)
    ground=np.asarray(f['neighbors'][:,:10],dtype=np.int64)
np.save(DATA/'base.npy',base)
rng=np.random.default_rng(20261114)
order=rng.permutation(len(query))
splits={'train':order[:1024],'validation':order[1024:1280],'test':order[1280:2304]}
assert len(np.unique(np.concatenate(list(splits.values()))))==2304
query_fingerprints=[set(map(bytes,query[ids])) for ids in splits.values()]
assert [len(s) for s in query_fingerprints]==[1024,256,1024]
assert all(not query_fingerprints[i] & query_fingerprints[j] for i in range(3) for j in range(i))
for name,chosen in splits.items():
    np.save(DATA/f'{name}_queries.npy',query[chosen])
    np.save(DATA/f'{name}_query_ids.npy',chosen)
    np.save(DATA/f'{name}_groundtruth.npy',ground[chosen])
path=DATA/'sift_hnsw_m16.index'
if path.exists():
    index=faiss.read_index(str(path))
else:
    index=faiss.IndexHNSWFlat(base.shape[1],16)
    index.hnsw.efConstruction=100
    index.add(base)
    faiss.write_index(index,str(path))
print('built',len(base),'seconds',time.perf_counter()-start,flush=True)
graph=index.hnsw
neighbors=faiss.vector_to_array(graph.neighbors)
offsets=faiss.vector_to_array(graph.offsets).astype(np.int64)
levels=faiss.vector_to_array(graph.cum_nneighbor_per_level)
adjacency=np.empty((len(base),32),np.int32)
for lo in range(0,len(base),32768):
    ix=offsets[lo:min(lo+32768,len(base)),None]+np.arange(32)[None,:]
    adjacency[lo:lo+32768]=neighbors[ix]
np.save(DATA/'adjacency.npy',adjacency)
np.save(DATA/'upper_node_mask.npy',faiss.vector_to_array(graph.levels)>1)
np.savez(DATA/'graph.npz',neighbors=neighbors,offsets=offsets,levels=levels,
         entry_point=graph.entry_point,max_level=graph.max_level)
print('graph ready',flush=True)


def distance(q, ids):
    delta=base[ids]-q
    return np.einsum('ij,ij->i',delta,delta)


def trace(q, ef):
    # Standard HNSW greedy upper levels then base-layer ef best-first search.
    top=graph.entry_point
    top_distance=float(distance(q,[top])[0])
    for level in range(graph.max_level,0,-1):
        while True:
            adj=neighbors[offsets[top]+levels[level]:offsets[top]+levels[level+1]]
            adj=adj[adj>=0]
            if not len(adj):break
            ds=distance(q,adj)
            pos=int(np.argmin(ds))
            if ds[pos]>=top_distance:break
            top=int(adj[pos]);top_distance=float(ds[pos])
    candidates=[(top_distance,top)]
    results=[(-top_distance,-top)]
    visited={top}
    waves=[[top]];parents=[-1]
    while candidates:
        value,v=heapq.heappop(candidates)
        if len(results)>=ef and value>-results[0][0]:break
        wave=[int(i) for i in adjacency[v] if i>=0 and int(i) not in visited]
        visited.update(wave)
        if wave:
            distances=distance(q,wave)
            for node,dist in zip(wave,distances):
                dist=float(dist)
                if len(results)<ef or dist<-results[0][0]:
                    heapq.heappush(candidates,(dist,node))
                    heapq.heappush(results,(-dist,-node))
                    if len(results)>ef:heapq.heappop(results)
        waves.append(wave);parents.append(v)
    ranked=[node for _,node in sorted([(-d,-i) for d,i in results])[:10]]
    return waves,parents,ranked

# Pick the smallest standard ef meeting mean validation Recall@10 >=.95.
validation=[]
for ef in (32,64,96,128,192,256):
    recalls=[]
    for qi in splits['validation']:
        _,_,ans=trace(query[qi],ef)
        recalls.append(len(set(ans)&set(ground[qi]))/10)
    validation.append({'ef':ef,'recall10':float(np.mean(recalls))})
    print('validation',validation[-1],flush=True)
    if np.mean(recalls)>=.95:break
metadata={'dataset':'SIFT1M','source_url':'https://ann-benchmarks.com/sift-128-euclidean.hdf5',
          'n':len(base),'dim':base.shape[1],'vector_bytes':base.shape[1]*4,'vectors_per_page':4096//(base.shape[1]*4),
          'm':16,'efConstruction':100,'efSearch':ef,'split_seed':20261114,'ef_selection':validation,
          'trace_algorithm':'standard unbounded candidate heap and ef-size result heap, frontier barrier per expansion',
          'upper_navigation':'upper navigation excluded from timing; raw bottom-layer trace includes upper nodes, requiring an explicit upper-node bypass for permanent HBM residency'}
index.hnsw.efSearch=ef
index.hnsw.search_bounded_queue=False
for name,chosen in splits.items():
    traces=[];parents=[];answers=[];recalls=[]
    for j,qi in enumerate(chosen):
        waves,p,ans=trace(query[qi],ef)
        traces.append(waves);parents.append(p);answers.append(ans)
        recalls.append(len(set(ans)&set(ground[qi]))/10)
        if (j+1)%128==0: print(name,j+1,flush=True)
    (ROOT/f'{name}_trace.json').write_text(json.dumps(traces))
    (ROOT/f'{name}_parents.json').write_text(json.dumps(parents))
    np.save(DATA/f'{name}_answers.npy',answers)
    _,native=index.search(query[chosen],10)
    metadata[name]={'queries':len(chosen),'recall10':float(np.mean(recalls)),
                    'native_recall10':float(np.mean([len(set(a)&set(b))/10 for a,b in zip(native,ground[chosen])])),
                    'native_answer_equal_fraction':float(np.mean([set(a)==set(b) for a,b in zip(native,answers)])),
                    'mean_visited':float(np.mean([sum(map(len,q)) for q in traces])),
                    'mean_nonempty_frontiers':float(np.mean([sum(bool(w) for w in q) for q in traces]))}
    (ROOT/'trace_metadata.json').write_text(json.dumps(metadata,indent=2))
    print(name,metadata[name],flush=True)
metadata['current_run_seconds']=time.perf_counter()-start
metadata['source_sha256']=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
(ROOT/'trace_metadata.json').write_text(json.dumps(metadata,indent=2))
