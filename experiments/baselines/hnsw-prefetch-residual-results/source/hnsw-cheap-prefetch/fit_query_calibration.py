"""Final bounded calibration: original train-query visited pairs only."""
from pathlib import Path
import gzip,json,hashlib
from collections import Counter
import numpy as np
from surrogates import Surrogate
R=Path(__file__).resolve().parent;D=R.parent/'hnsw-layout-generalization/data';OLD=D.parent
base=np.load(D/'base.npy',mmap_mode='r');train=json.loads((OLD/'train4096_trace.json').read_text());qids=np.load(D/'train4096_query_ids.npy');qvec=np.load(D/'train4096_queries.npy')
rng=np.random.default_rng(20261118);pairs=[];nodes=[];truth=[]
for qi,(waves,q) in enumerate(zip(train,qvec)):
    ids=np.array([v for w in waves for v in w],np.int32)
    chosen=rng.choice(ids,min(64,len(ids)),replace=False);nodes.append(chosen)
    delta=base[chosen]-q;truth.extend(np.einsum('nd,nd->n',delta,delta).tolist());pairs.extend((int(qids[qi]),int(v)) for v in chosen)
truth=np.asarray(truth,np.float64);np.save(R/'calibration_training_pairs.npy',np.asarray(pairs,np.int32));out={}
for m in [4,8,16]:
    model=Surrogate(f'pq{m}');energy=np.load(R/f'residual_energy_pq{m}.npy');adc=[];res=[]
    for ids,q in zip(nodes,qvec):
        adc.extend(model.score(model.prepare(q),ids).tolist());res.extend(energy[np.arange(m)[None,:],model.codes[ids]].sum(axis=1).tolist())
    design=np.column_stack([adc,res,np.ones(len(adc))]);coef=np.linalg.lstsq(design,truth,rcond=None)[0].astype(np.float32)
    np.save(R/f'query_calibration_pq{m}.npy',coef)
    out[f'pq{m}t']={'coefficients':coef.tolist(),'training_pairs':len(truth),'training_queries':len(qvec),'max_pairs_per_query':64,'training_only':'original train4096 visited vector/query pairs','seed':20261118,'rmse_adc':float(np.sqrt(np.mean((design[:,0]-truth)**2))),'rmse_database_corrected':float(np.sqrt(np.mean((design[:,0]+design[:,1]-truth)**2))),'rmse_query_calibrated':float(np.sqrt(np.mean((design@coef-truth)**2)))}
    print(m,out[f'pq{m}t'],flush=True)
    (R/'query_calibration_metadata.json').write_text(json.dumps(out,indent=2))
meta=json.loads((R/'code_metadata.json').read_text())
for m in [4,8,16]:
    value=dict(meta['methods'][f'pq{m}c']);value['model_bytes']+=12;value['score']='frontier affine ADC/residual estimate fitted originaltrainingquery visited pairs, exactknownqueue';meta['methods'][f'pq{m}t']=value
for p in R.glob('query_calibration_*.npy'):meta['sha256'][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
meta['sha256']['calibration_training_pairs.npy']=hashlib.sha256((R/'calibration_training_pairs.npy').read_bytes()).hexdigest()
(R/'code_metadata.json').write_text(json.dumps(meta,indent=2))
