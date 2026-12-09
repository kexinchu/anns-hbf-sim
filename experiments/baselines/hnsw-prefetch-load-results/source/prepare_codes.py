"""Train surrogate representations on database vectors only, never queries."""
from pathlib import Path
import json,time,hashlib,platform,sys
import numpy as np
import faiss
R=Path(__file__).resolve().parent;D=R.parent/'hnsw-layout-generalization/data'
faiss.omp_set_num_threads(4)
x=np.load(D/'base.npy',mmap_mode='r');rng=np.random.default_rng(20261117)
ids=rng.choice(len(x),50000,replace=False);sample=np.asarray(x[ids],dtype=np.float32)
np.save(R/'code_training_ids.npy',ids)
mean=sample.mean(axis=0);centered=sample-mean
values,vectors=np.linalg.eigh(centered.T@centered/len(sample));basis=vectors[:,::-1].T.copy().astype(np.float32)
np.save(R/'mean_pca.npy',mean)
meta={'training':'database sample only; no query vectors or query labels','seed':20261117,'database_training_vectors':50000,
      'execution':{'hostname':platform.node(),'platform':platform.platform(),'python':sys.executable,'numpy':np.__version__,'faiss':faiss.__version__},'methods':{}}
for d in [4,8,16]:
    started=time.perf_counter();b=basis[:d].copy();projections=np.empty((len(x),d),np.float32)
    for lo in range(0,len(x),50000):projections[lo:lo+50000]=(x[lo:lo+50000]-mean)@b.T
    scales=np.maximum(np.max(np.abs(projections),axis=0)/127,1e-10).astype(np.float32)
    codes=np.clip(np.rint(projections/scales),-127,127).astype(np.int8)
    np.save(R/f'codes_pca{d}.npy',codes);np.save(R/f'basis_pca{d}.npy',b);np.save(R/f'scales_pca{d}.npy',scales)
    meta['methods'][f'pca{d}']={'kind':'pca_int8','dimension':d,'code_bytes':int(codes.nbytes),'model_bytes':int(b.nbytes+scales.nbytes+mean.nbytes),'query_scratch_bytes':4*d,'score':'squared distance in identical projected space for all queue and frontier candidates','seconds':time.perf_counter()-started}
    (R/'code_metadata.json').write_text(json.dumps(meta,indent=2));print('done',f'pca{d}',flush=True)
for m in [4,8,16]:
    started=time.perf_counter();pq=faiss.ProductQuantizer(128,m,8);pq.cp.niter=20;pq.cp.seed=20261117
    pq.train(sample)
    codes=np.empty((len(x),m),np.uint8)
    for lo in range(0,len(x),50000):codes[lo:lo+50000]=pq.compute_codes(np.ascontiguousarray(x[lo:lo+50000]))
    centers=faiss.vector_to_array(pq.centroids).reshape(m,256,128//m).copy()
    np.save(R/f'codes_pq{m}.npy',codes);np.save(R/f'centroids_pq{m}.npy',centers)
    meta['methods'][f'pq{m}']={'kind':'pq8','subquantizers':m,'code_bytes':int(codes.nbytes),'model_bytes':int(centers.nbytes),'query_scratch_bytes':m*256*4,'score':'ADC to reconstructed centroid; identical surrogate for queue and frontier candidates','seconds':time.perf_counter()-started}
    (R/'code_metadata.json').write_text(json.dumps(meta,indent=2));print('done',f'pq{m}',meta['methods'][f'pq{m}']['seconds'],flush=True)
meta['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.npy') if p.name.startswith(('codes_','basis_','scales_','centroids_','mean_','code_training'))}
(R/'code_metadata.json').write_text(json.dumps(meta,indent=2))
