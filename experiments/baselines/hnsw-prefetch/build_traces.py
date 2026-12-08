"""Causal queue snapshots, preserving frozen SIFT1M HNSW search semantics."""
from pathlib import Path
import gzip,heapq,json,hashlib,time
import numpy as np
import faiss,h5py
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'hnsw-layout-generalization';DATA=OLD/'data'
faiss.omp_set_num_threads(1)
base=np.load(DATA/'base.npy',mmap_mode='r')
adjacency=np.load(DATA/'adjacency.npy',mmap_mode='r')
upper=np.load(DATA/'upper_node_mask.npy')
index=faiss.read_index(str(DATA/'sift_hnsw_m16.index'));graph=index.hnsw
neighbors=faiss.vector_to_array(graph.neighbors)
offsets=faiss.vector_to_array(graph.offsets).astype(np.int64)
levels=faiss.vector_to_array(graph.cum_nneighbor_per_level)
index.hnsw.efSearch=64;index.hnsw.search_bounded_queue=False

def distance(q,ids):
    delta=base[ids]-q
    return np.einsum('ij,ij->i',delta,delta)

def trace(q,ef=64,include_frontier=False):
    top=graph.entry_point;top_distance=float(distance(q,[top])[0])
    for level in range(graph.max_level,0,-1):
        while True:
            adj=neighbors[offsets[top]+levels[level]:offsets[top]+levels[level+1]];adj=adj[adj>=0]
            if not len(adj):break
            ds=distance(q,adj);pos=int(np.argmin(ds))
            if ds[pos]>=top_distance:break
            top=int(adj[pos]);top_distance=float(ds[pos])
    candidates=[(top_distance,top)];results=[(-top_distance,-top)];visited={top}
    out=dict(demands=[[] if upper[top] else [top]],predictions=[[]],queue=[[]],parents=[-1],compute_counts=[1])
    if include_frontier:out.update(frontier_predictions=[[]],frontier_nodes=[[]])
    while candidates:
        value,v=heapq.heappop(candidates)
        if len(results)>=ef and value>-results[0][0]:break
        wave=[int(i) for i in adjacency[v] if i>=0 and int(i) not in visited]
        visited.update(wave)
        # Only already-computed scores are used. Queue entries invalid even at
        # the current threshold can never become viable as threshold decreases.
        known=[int(node) for score,node in heapq.nsmallest(8,candidates) if len(results)<ef or score<=-results[0][0]]
        predicted=[[int(i) for i in adjacency[node] if i>=0 and int(i) not in visited and not upper[i]] for node in known]
        if include_frontier:
            out['frontier_nodes'].append(wave)
            out['frontier_predictions'].append([[int(i) for i in adjacency[node] if i>=0 and int(i) not in visited and not upper[i]] for node in wave])
        out['demands'].append([i for i in wave if not upper[i]])
        out['predictions'].append(predicted);out['queue'].append(known);out['parents'].append(v);out['compute_counts'].append(len(wave))
        if wave:
            distances=distance(q,wave)
            for node,dist in zip(wave,distances):
                dist=float(dist)
                if len(results)<ef or dist<-results[0][0]:
                    heapq.heappush(candidates,(dist,node));heapq.heappush(results,(-dist,-node))
                    if len(results)>ef:heapq.heappop(results)
    out['answers']=[node for _,node in sorted([(-d,-i) for d,i in results])[:10]]
    return out

if __name__=='__main__':
    with h5py.File(DATA/'sift-128-euclidean.hdf5','r') as f:
        queries=np.asarray(f['test'],dtype=np.float32);truth=np.asarray(f['neighbors'][:,:10])
    splits={name:np.load(DATA/f'{name}_query_ids.npy') for name in ('train4096','validation')}
    splits['confirm']=np.load(ROOT.parent/'hnsw-layout-diagnosis/confirm_query_ids.npy')
    excluded=set(np.concatenate([*splits.values(),np.load(DATA/'test_query_ids.npy')]).tolist())
    seed=20261116
    splits['holdout']=np.random.default_rng(seed).permutation([i for i in range(len(queries)) if i not in excluded])[:1024]
    assert not set(map(bytes,queries[splits['holdout']]))&set(map(bytes,queries[list(excluded)]))
    metadata=dict(seed=seed,dataset='SIFT1M',efSearch=64,queue_depth=8,new_holdout_excluded=['train4096','validation','test','confirm'],query_content_disjoint=True,snapshot='after parent pop and current wave visited; before current distances; known stopping threshold filters candidates',upper_vectors='HBM bypass in demand and prediction; retained for computation and search',splits={})
    for name,ids in splits.items():
        start=time.perf_counter();np.save(ROOT/f'{name}_query_ids.npy',ids)
        oldpath=OLD/f'{name}_io_trace.json' if name in ('train4096','validation') else ROOT.parent/'hnsw-layout-diagnosis/confirm_trace.json'
        old=json.loads(oldpath.read_text()) if name!='holdout' else None
        _,native=index.search(queries[ids],10)
        answers=[];waves=0;prediction_addresses=0
        target=ROOT/f'{name}_causal.json.gz'
        temporary=target.with_suffix('.tmp.gz')
        with gzip.open(temporary,'wt',compresslevel=3) as f:
            f.write('[')
            for j,qi in enumerate(ids):
                rec=trace(queries[qi]);rec['query_id']=int(qi)
                assert set(rec['answers'])==set(native[j]),(name,j,'native mismatch')
                if old is not None:assert rec['demands']==old[j],(name,j,'frozen demand mismatch')
                for demand,groups in zip(rec['demands'],rec['predictions']):
                    assert not set(demand)&set(x for g in groups for x in g)
                if j:f.write(',')
                json.dump(rec,f,separators=(',',':'))
                answers.append(rec['answers']);waves+=len(rec['demands']);prediction_addresses+=sum(sum(map(len,g)) for g in rec['predictions'])
                if (j+1)%256==0:print(name,j+1,flush=True)
            f.write(']')
        temporary.replace(target)
        info=dict(queries=len(ids),waves=waves,prediction_addresses=prediction_addresses,native_answer_set_agreement=1.0,frozen_demand_agreement=1.0 if old is not None else None,recall10=float(np.mean([len(set(a)&set(b))/10 for a,b in zip(answers,truth[ids])])),seconds=time.perf_counter()-start,sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        metadata['splits'][name]=info
        (ROOT/'trace_metadata.json').write_text(json.dumps(metadata,indent=2));print(name,info,flush=True)
