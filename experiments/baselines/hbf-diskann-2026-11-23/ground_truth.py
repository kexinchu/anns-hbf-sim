import os, json, time, struct
import numpy as np
import cupy as cp
from cuvs.neighbors import brute_force
from pathlib import Path
p=Path('/home/kec23008/ANNS-Data/LAION10M')
def mapped(name):
    with open(p/name,'rb') as f:n,d=struct.unpack('II',f.read(8))
    return np.memmap(p/name,dtype=np.float32,offset=8,shape=(n,d))
base=mapped('base.10M.fbin');queries=mapped('query.10k.fbin')[:4608]
print('Loading base',base.shape,flush=True)
x=cp.asarray(base);q=cp.asarray(queries)
index=brute_force.build(x,metric='sqeuclidean')
ids=[];dist=[]
for start in range(0,len(q),128):
    dd,ii=brute_force.search(index,q[start:start+128],10)
    ids.append(cp.asnumpy(ii));dist.append(cp.asnumpy(dd))
    print('GT',start+ii.shape[0],flush=True)
np.save('exact_l2_ids.npy',np.concatenate(ids));np.save('exact_l2_dist.npy',np.concatenate(dist))
json.dump({'N':len(base),'D':base.shape[1],'queries':len(q),'metric':'raw FP32 squared L2','engine':'native cuVS brute_force','gpu':cp.cuda.runtime.getDeviceProperties(0)['name'].decode()},open('gt_manifest.json','w'),indent=2)
