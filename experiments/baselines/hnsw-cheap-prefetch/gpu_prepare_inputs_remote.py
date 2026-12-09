"""Run ONLY on the authorized remote host after new model training completes."""
from pathlib import Path
import gzip,json,hashlib
import numpy as np
from budget import ledger
R=Path(__file__).resolve().parent;D=R.parent/'hnsw-layout-generalization/data';G=R/'gpu_measurements/inputs';G.mkdir(parents=True,exist_ok=True)
with gzip.open(R/'validation_causal.json.gz','rt') as f:rows=json.load(f)
queries=np.load(R/'validation_queries.npy');qoff=np.r_[0,np.cumsum([len(q['demands']) for q in rows])].astype(np.int32);nw=int(qoff[-1]);nq=len(rows)
ids=np.full((nw,40),-1,np.int32);known=np.zeros((nw,40),np.float32);counts=np.zeros(nw,np.int32);qn=np.zeros(nw,np.int32);parents=np.empty(nw,np.int32);all_frontier=[]
w=0
for query in rows:
 for queue,ks,frontier,parent in zip(query['queue'],query['queue_scores'],query['frontier_nodes'],query['parents']):
  a=queue+frontier;assert len(a)<=40;ids[w,:len(a)]=a;counts[w]=len(a);qn[w]=len(queue);known[w,:len(queue)]=ks;parents[w]=parent;all_frontier.extend(frontier);w+=1
raw_ids=np.unique(np.asarray(all_frontier,np.int32));base=np.load(D/'base.npy',mmap_mode='r');raw=np.asarray(base[raw_ids],np.float32)
np.array([nq,nw,len(raw_ids)],np.int32).tofile(G/'header.bin')
for name,a in [('queries',queries),('qoff',qoff),('ids',ids),('known',known),('counts',counts),('qn',qn),('raw_ids',raw_ids),('raw',raw),('parents',parents)]:a.tofile(G/f'{name}.bin')
for model in ['pq4','pq8','pq16','pca4','pca8','pca16']:
 for prefix in (['codes','centroids','residual_energy','query_calibration'] if model.startswith('pq') else ['codes','basis','scales']):np.load(R/f'{prefix}_{model}.npy').tofile(G/f'{prefix}_{model}.bin')
np.load(R/'mean_pca.npy').tofile(G/'mean_pca.bin')
pages=np.asarray(np.load(R.parent/'hnsw-layout-diagnosis/objective_long_0.npy'),np.int32);inverse=np.argsort(pages,kind='stable').astype(np.int32);rank=np.empty(len(pages),np.int32);rank[inverse]=np.arange(len(pages),dtype=np.int32);assert np.array_equal(rank//8,pages);rank.tofile(G/'rank.bin')
upper=np.load(D/'upper_node_mask.npy');upperids=np.flatnonzero(upper);uslots=np.full(len(upper),-1,np.int32);uslots[upperids]=np.arange(len(upperids),dtype=np.int32);uslots.tofile(G/'upper_slots.bin');upper.astype(np.uint8).tofile(G/'upper.bin');np.asarray(np.load(D/'adjacency.npy'),np.int32).tofile(G/'adjacency.bin')
np.array([len(upperids)],np.int32).tofile(G/'upper_count.bin');order=np.load(R/'gorder_train_hot_order.npy');compact={}
for mib in [0,8,16,32]:
 n=0 if mib==0 else ledger(mib,{'query_scratch_bytes':1024})['cache_pages'];pages=order[:n]
 slots=np.full(125000,-1,np.int32);slots[pages]=np.arange(n,dtype=np.int32);slots.tofile(G/f'compact_slots{mib}.bin')
 cachedids=inverse[(pages[:,None]*8+np.arange(8)[None,:]).ravel()];compactraw=np.concatenate([np.asarray(base[upperids]),np.asarray(base[cachedids])],axis=0).astype(np.float32);compactraw.tofile(G/f'compact_raw{mib}.bin')
 perwave=np.zeros(nw,np.int32)
 for wi in range(nw):
  v=ids[wi,qn[wi]:counts[wi]];perwave[wi]=np.count_nonzero((uslots[v]>=0)|(slots[rank[v]//8]>=0))
 perwave.tofile(G/f'compact_counts{mib}.bin');compact[str(mib)]={'pinned_pages':int(n),'raw_compact_bytes':int(compactraw.nbytes),'common_upper_bytes':int(len(upperids)*512),'pinned_payload_bytes':int(n*4096),'cache_directory_bytes':int(slots.nbytes),'mean_frontier_vectors_resident':float(perwave.mean()),'scope':'actual Gorder train-hot pages, all available pages pinned, plus common upper vectors; pernode rank+upper+pagecache lookup timed'}
manifest={'queries':nq,'waves':nw,'unique_frontier_vectors':len(raw_ids),'full_codes_n':1_000_000,'sparse_base_gpu_fixture_bytes':512_000_000,'sparse_raw_input_bytes':raw.nbytes,'compact_exact':compact,'common_rank_map_bytes':rank.nbytes,'common_upper_map_bytes':uslots.nbytes,'scope':'remote-generated new trained assets, validation only; fixture allocation is not deployment memory budget','source_trace_sha256':hashlib.sha256((R/'validation_causal.json.gz').read_bytes()).hexdigest(),'model_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('codes_*.npy')}}
(G/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
