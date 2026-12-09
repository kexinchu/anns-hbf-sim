"""Train-only PQ reconstruction-energy calibration, preserving exact known scores."""
from pathlib import Path
import gzip,json,hashlib
from collections import Counter
import numpy as np
from surrogates import Surrogate
R=Path(__file__).resolve().parent;D=R.parent/'hnsw-layout-generalization/data'
x=np.load(D/'base.npy',mmap_mode='r');training=np.load(R/'code_training_ids.npy');queries=json.load(gzip.open(R/'validation_causal.json.gz','rt'));vectors=np.load(R/'validation_queries.npy');out={}
for m in [4,8,16]:
    model=Surrogate(f'pq{m}');sample=np.asarray(x[training]).reshape(len(training),m,-1);codes=model.codes[training]
    residual=np.empty((m,256),np.float32)
    for j in range(m):
        delta=sample[:,j]-model.centroids[j,codes[:,j]];energy=np.einsum('nd,nd->n',delta,delta)
        count=np.bincount(codes[:,j],minlength=256);sums=np.bincount(codes[:,j],weights=energy,minlength=256)
        residual[j]=np.divide(sums,np.maximum(count,1)).astype(np.float32)
    np.save(R/f'residual_energy_pq{m}.npy',residual)
    counts=Counter()
    for q,vector in zip(queries,vectors):
        lut=model.prepare(vector)+residual
        for wi in range(1,len(q['parents'])-1):
            known=q['queue'][wi];new=q['frontier_nodes'][wi];truth=q['parents'][wi+1];ids=known[:1]+new
            scores=np.concatenate([np.asarray(q['queue_scores'][wi][:1],np.float32),model.score(lut,new)])
            rank=[ids[j] for j in np.argsort(scores,kind='stable')]
            counts['stages']+=1;counts['known_parent']+=int(bool(known) and truth==known[0]);counts['new_parent']+=int(truth in new)
            for k in [1,2,4,8]:counts[f'top{k}_correct']+=int(truth in rank[:k])
            counts['false_new_promotion']+=int(rank[0] in new and truth not in new)
    out[f'pq{m}_residual']={'fit':'base50k code-conditional mean squared reconstruction residual; no query labels','extra_model_bytes':residual.nbytes,'counts':dict(counts),'accuracy':{k:counts[f'top{k}_correct']/counts['stages'] for k in [1,2,4,8]}}
    print(f'pq{m}',out[f'pq{m}_residual'],flush=True)
    (R/'pq_residual_validation.json').write_text(json.dumps(out,indent=2))
meta=json.loads((R/'code_metadata.json').read_text())
for m in [4,8,16]:
    value=dict(meta['methods'][f'pq{m}'])
    value['model_bytes']+=m*256*4
    value['extra_residual_model_bytes']=m*256*4
    value['shared_code_asset']=f'codes_pq{m}.npy'
    value['score']='frontier ADC plus database-trained code-conditional residual energy, compared against exact known queue distances'
    meta['methods'][f'pq{m}c']=value
    path=R/f'residual_energy_pq{m}.npy';meta['sha256'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
(R/'code_metadata.json').write_text(json.dumps(meta,indent=2))
