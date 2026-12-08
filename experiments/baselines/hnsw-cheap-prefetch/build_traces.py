"""New causal snapshots; current-frontier true scores never enter policy input."""
from pathlib import Path
import gzip,heapq,json,hashlib,time,sys,platform
import numpy as np
import faiss,h5py
R=Path(__file__).resolve().parent;OLD=R.parent/'hnsw-layout-generalization';D=OLD/'data'
faiss.omp_set_num_threads(1)
base=np.load(D/'base.npy',mmap_mode='r');adjacency=np.load(D/'adjacency.npy',mmap_mode='r');upper=np.load(D/'upper_node_mask.npy')
index=faiss.read_index(str(D/'sift_hnsw_m16.index'));graph=index.hnsw
neighbors=faiss.vector_to_array(graph.neighbors);offsets=faiss.vector_to_array(graph.offsets).astype(np.int64);levels=faiss.vector_to_array(graph.cum_nneighbor_per_level)
index.hnsw.efSearch=64;index.hnsw.search_bounded_queue=False
def distance(q,ids):
    delta=base[ids]-q;return np.einsum('ij,ij->i',delta,delta)
def trace(q,ef=64):
    top=graph.entry_point;td=float(distance(q,[top])[0])
    for level in range(graph.max_level,0,-1):
        while True:
            adj=neighbors[offsets[top]+levels[level]:offsets[top]+levels[level+1]];adj=adj[adj>=0]
            if not len(adj):break
            ds=distance(q,adj);pos=int(np.argmin(ds))
            if ds[pos]>=td:break
            top=int(adj[pos]);td=float(ds[pos])
    candidates=[(td,top)];results=[(-td,-top)];visited={top}
    out=dict(demands=[[] if upper[top] else [top]],predictions=[[]],queue=[[]],queue_scores=[[]],parents=[-1],compute_counts=[1],frontier_nodes=[[]],frontier_predictions=[[]])
    while candidates:
        value,v=heapq.heappop(candidates)
        if len(results)>=ef and value>-results[0][0]:break
        wave=[int(i) for i in adjacency[v] if i>=0 and int(i) not in visited];visited.update(wave)
        known=[(float(score),int(node)) for score,node in heapq.nsmallest(8,candidates) if len(results)<ef or score<=-results[0][0]]
        def pred(node):return [int(i) for i in adjacency[node] if i>=0 and int(i) not in visited and not upper[i]]
        out['demands'].append([i for i in wave if not upper[i]])
        out['predictions'].append([pred(n) for _,n in known]);out['queue'].append([n for _,n in known]);out['queue_scores'].append([d for d,_ in known])
        out['frontier_nodes'].append(wave);out['frontier_predictions'].append([pred(n) for n in wave]);out['parents'].append(v);out['compute_counts'].append(len(wave))
        if wave:
            for node,dist in zip(wave,distance(q,wave)):
                dist=float(dist)
                if len(results)<ef or dist<-results[0][0]:
                    heapq.heappush(candidates,(dist,node));heapq.heappush(results,(-dist,-node))
                    if len(results)>ef:heapq.heappop(results)
    out['answers']=[node for _,node in sorted([(-d,-i) for d,i in results])[:10]]
    return out
if __name__=='__main__':
    with h5py.File(D/'sift-128-euclidean.hdf5','r') as f:queries=np.asarray(f['test'],np.float32);truth=np.asarray(f['neighbors'][:,:10])
    exclusion_paths=[D/'train4096_query_ids.npy',D/'validation_query_ids.npy',D/'test_query_ids.npy',R.parent/'hnsw-layout-diagnosis/confirm_query_ids.npy',R.parent/'hnsw-prefetch/holdout_query_ids.npy',R/'prior_local_fresh_query_ids.npy']
    excluded=set(np.concatenate([np.load(p) for p in exclusion_paths]).tolist());seed=20261118
    remaining_ids=[i for i in range(len(queries)) if i not in excluded]
    old_contents=set(map(bytes,queries[list(excluded)]));eligible=[];eligible_contents=set();content_aliases=[];within_pool_duplicates=[]
    for i in remaining_ids:
        content=bytes(queries[i])
        if content in old_contents:content_aliases.append(i);continue
        if content in eligible_contents:within_pool_duplicates.append(i);continue
        eligible.append(i);eligible_contents.add(content)
    assert len(eligible)>=1024,('insufficient untouched query contents',len(eligible))
    splits={'validation':np.load(D/'validation_query_ids.npy'),'fresh':np.random.default_rng(seed).permutation(eligible)[:1024]}
    assert not set(map(bytes,queries[splits['fresh']]))&set(map(bytes,queries[list(excluded)]))
    assert len(set(map(bytes,queries[splits['fresh']])))==1024
    metadata={'seed':seed,'excluded_ids':len(excluded),'candidate_ids_before_content_filter':len(remaining_ids),'content_aliases_of_used_queries':content_aliases,'within_candidate_pool_duplicate_ids':within_pool_duplicates,'eligible_unique_contents':len(eligible),'fresh_content_disjoint':True,'fresh_internal_contents_unique':True,'execution':{'hostname':platform.node(),'platform':platform.platform(),'python':sys.executable,'faiss':faiss.__version__},'snapshot':'after parent pop and current-wave visited; before current distances; exact scores only for prior queue nodes','splits':{}}
    for name,ids in splits.items():
        np.save(R/f'{name}_query_ids.npy',ids);np.save(R/f'{name}_queries.npy',queries[ids]);start=time.perf_counter()
        _,native=index.search(queries[ids],10);old=json.load(gzip.open(R.parent/'hnsw-prefetch/validation_causal.json.gz','rt')) if name=='validation' else None
        target=R/f'{name}_causal.json.gz';answers=[];waves=0
        with gzip.open(target.with_suffix('.tmp.gz'),'wt',compresslevel=1) as f:
            f.write('[')
            for i,qi in enumerate(ids):
                rec=trace(queries[qi]);rec['query_id']=int(qi)
                assert set(rec['answers'])==set(native[i]),(name,i,'native mismatch')
                if old is not None:
                    for key in ['demands','predictions','queue','parents','compute_counts']:assert rec[key]==old[i][key],(i,key)
                if i:f.write(',')
                json.dump(rec,f,separators=(',',':'));answers.append(rec['answers']);waves+=len(rec['demands'])
                if (i+1)%128==0:print(name,i+1,flush=True)
            f.write(']')
        target.with_suffix('.tmp.gz').replace(target)
        metadata['splits'][name]={'queries':len(ids),'waves':waves,'native_answer_set_agreement':1.0,'recall10':float(np.mean([len(set(a)&set(b))/10 for a,b in zip(answers,truth[ids])])),'seconds':time.perf_counter()-start,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
        (R/'trace_metadata.json').write_text(json.dumps(metadata,indent=2));print(metadata['splits'][name],flush=True)
