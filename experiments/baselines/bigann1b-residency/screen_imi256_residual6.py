"""Optimistic GT100-only reconstruction scoring screen; not full-library recall."""
from pathlib import Path
import numpy as np,faiss,json,time,traceback
r=Path('/data/bigann1b-gate');faiss.omp_set_num_threads(4)
x=np.memmap(r/'base.bin','u1','r',offset=8,shape=(10**9,128))
q=np.memmap(r/'query.bin','u1','r',offset=8,shape=(10000,128))
g=np.memmap(r/'gt.bin','<u4','r',offset=8,shape=(10000,100))
coarse_path=r/'imi256-screen-centers.npy'
if coarse_path.exists():c=np.load(coarse_path)
else:
    sample=x[np.random.default_rng(99813).integers(len(x),size=65536)].astype('f4')
    trained=[]
    for half in range(2):
        km=faiss.Kmeans(64,256,niter=25,seed=41311+half)
        km.train(np.ascontiguousarray(sample[:,half*64:(half+1)*64]))
        trained.append(km.centroids)
    c=np.array(trained);np.save(coarse_path,c)
    del sample
routers=[]
for j in range(2):
    router=faiss.IndexFlatL2(64);router.add(np.ascontiguousarray(c[j]));routers.append(router)
def coarse(v):
    labels=[routers[j].search(np.ascontiguousarray(v[:,j*64:(j+1)*64]),1)[1][:,0] for j in range(2)]
    return np.concatenate([c[j,labels[j]] for j in range(2)],axis=1)
train=x[np.random.default_rng(8317).integers(len(x),size=65536)].astype('f4');train-=coarse(train)
for name in ('PQ16x3','PQ8x6','PRQ4x3x4','RQ6x8','LSQ6x8','OPQ16,PQ16x3'):
    path=r/f'imi256-residual6-{name}.json'
    if path.exists():continue
    try:
        print('training',name,flush=True)
        index=faiss.index_factory(128,name);index.train(train)
        faiss.write_index(index,str(r/f'imi256-residual6-{name}.faiss'))
        hits=[]
        for lo in range(0,len(q),16):
            v=x[g[lo:lo+16]].reshape(-1,128).astype('f4');base=coarse(v)
            rec=(base+index.sa_decode(index.sa_encode(v-base))).reshape(-1,100,128)
            dist=np.square(rec-q[lo:lo+16,None]).sum(2)
            hits.extend((np.argsort(dist,axis=1,kind='stable')[:,:10]<10).sum(1).tolist())
            upper=(sum(hits)+10*(len(q)-len(hits)))/(10*len(q))
            if upper<.95:break
        result=dict(codec=name,code_bytes=index.sa_code_size(),queries=len(hits),hits=hits,optimistic_full_query_upper=upper,coarse_bits_per_vector=16,implicit_ids_possible_only_with_flat_order=True,scope='GT100 only, native IMI residual reconstruction scoring; not full-library recall or residency')
        path.write_text(json.dumps(result));print(name,upper,len(hits),flush=True)
    except Exception:
        (r/f'imi256-residual6-{name}.error').write_text(traceback.format_exc());raise
