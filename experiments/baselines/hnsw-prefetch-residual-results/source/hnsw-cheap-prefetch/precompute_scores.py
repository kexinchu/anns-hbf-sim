"""Reference score arrays; no model fitting or latency selection on fresh queries."""
from pathlib import Path
import gzip,json,hashlib,sys
import numpy as np
from surrogates import Surrogate
R=Path(__file__).resolve().parent
metadata=json.loads((R/'score_metadata.json').read_text()) if (R/'score_metadata.json').exists() else {}
for split in ['validation','fresh']:
    queries=json.load(gzip.open(R/f'{split}_causal.json.gz','rt'));vectors=np.load(R/f'{split}_queries.npy')
    qwave=np.concatenate([[0],np.cumsum([len(q['demands']) for q in queries])]).astype(np.int64)
    qo=np.concatenate([[0],np.cumsum([len(ids) for q in queries for ids in q['queue']])]).astype(np.int64)
    fo=np.concatenate([[0],np.cumsum([len(ids) for q in queries for ids in q['frontier_nodes']])]).astype(np.int64)
    qids=np.array([i for q in queries for ids in q['queue'] for i in ids],np.int32)
    fids=np.array([i for q in queries for ids in q['frontier_nodes'] for i in ids],np.int32)
    exactq=np.array([s for q in queries for ss in q['queue_scores'] for s in ss],np.float32)
    for name in (sys.argv[1:] or ['pq4','pq8','pq16','pca4','pca8','pca16','pq4c','pq8c','pq16c','pq4t','pq8t','pq16t']):
        model=Surrogate(name);qs=np.empty(len(qids),np.float32);fs=np.empty(len(fids),np.float32)
        for qi,vector in enumerate(vectors):
            first,last=qwave[qi:qi+2];a,b=qo[[first,last]];c,d=fo[[first,last]];prep=model.prepare(vector)
            qs[a:b]=exactq[a:b] if model.corrected else model.score(prep,qids[a:b]);fs[c:d]=model.score(prep,fids[c:d])
        target=R/f'{split}_{name}_scores.npz'
        np.savez(target,query_wave_offsets=qwave,queue_offsets=qo,frontier_offsets=fo,queue_scores=qs,frontier_scores=fs,query_ids=np.array([q['query_id'] for q in queries],np.int32))
        metadata[target.name]={'queries':len(queries),'waves':int(qwave[-1]),'queue_score_count':len(qs),'frontier_score_count':len(fs),'queue_exact':model.corrected,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
        print(split,name,'done',flush=True);(R/'score_metadata.json').write_text(json.dumps(metadata,indent=2))
