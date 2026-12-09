"""Generate reserved query assets only after a candidate-selection freeze exists."""
import socket,sys,json,gzip,hashlib,time
from pathlib import Path
assert socket.gethostname().startswith('cloudsys') or socket.gethostname().split('.')[0]=='kexin-server'
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R))
freeze=Path(sys.argv[1]).resolve()
assert freeze.exists(), 'selection must be frozen before confirmation assets'
outmeta=R/'confirmation527_trace_metadata.json'
assert not outmeta.exists(), 'do not silently regenerate held-out assets'
import numpy as np,h5py
import build_traces as B
from surrogates import Surrogate
ids=np.load(R/'confirmation527_query_ids.npy');vectors=np.load(R/'confirmation527_queries.npy')
reservation=json.loads((R/'confirmation527_reservation.json').read_text())
assert len(ids)==527 and len(set(ids.tolist()))==527
start=time.perf_counter()
_,native=B.index.search(vectors,10)
with h5py.File(B.D/'sift-128-euclidean.hdf5','r') as h:truth=np.asarray(h['neighbors'][:,:10])[ids]
traces=[];exact=[]
for j,(qid,v) in enumerate(zip(ids,vectors)):
 rec=B.trace(v);rec['query_id']=int(qid)
 assert set(rec['answers'])==set(native[j]), ('native mismatch',int(qid))
 traces.append(rec)
 exact.append(dict(query_id=int(qid),frontier_scores=[B.distance(v,fn).tolist() if fn else [] for fn in rec['frontier_nodes']]))
for suffix,data in [('causal',traces),('exact_frontier',exact)]:
 with gzip.open(R/f'confirmation527_{suffix}.json.gz','wt',compresslevel=1) as f:json.dump(data,f,separators=(',',':'))
qwave=np.r_[0,np.cumsum([len(q['demands']) for q in traces])].astype(np.int64)
qo=np.r_[0,np.cumsum([len(x) for q in traces for x in q['queue']])].astype(np.int64)
fo=np.r_[0,np.cumsum([len(x) for q in traces for x in q['frontier_nodes']])].astype(np.int64)
fids=np.array([v for q in traces for w in q['frontier_nodes'] for v in w],np.int32)
qs=np.array([s for q in traces for w in q['queue_scores'] for s in w],np.float32)
fs=np.empty(len(fids),np.float32);model=Surrogate('pq8t')
for j,v in enumerate(vectors):
 first,last=qwave[j:j+2];a,b=fo[[first,last]]
 fs[a:b]=model.score(model.prepare(v),fids[a:b])
np.savez(R/'confirmation527_pq8t_scores.npz',query_wave_offsets=qwave,queue_offsets=qo,frontier_offsets=fo,queue_scores=qs,frontier_scores=fs,query_ids=ids)
meta=dict(host=socket.gethostname(),freeze_path=str(freeze),freeze_sha256=hashlib.sha256(freeze.read_bytes()).hexdigest(),queries=527,waves=int(qwave[-1]),native_answer_set_agreement=1.,recall10=float(np.mean([len(set(q['answers'])&set(t))/10 for q,t in zip(traces,truth)])),seconds=time.perf_counter()-start,selection_or_latency_used=False)
meta['artifacts']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('confirmation527_*') if p.is_file()}
outmeta.write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
