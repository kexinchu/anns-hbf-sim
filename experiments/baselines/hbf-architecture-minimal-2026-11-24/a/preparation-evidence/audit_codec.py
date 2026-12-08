import argparse,json,struct
from pathlib import Path
import numpy as np
import cupy as cp
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import ivf_pq
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--name',required=True);a=p.parse_args()
r=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),8*1024**3));rmm.mr.set_current_device_resource(r);cp.cuda.set_allocator(rmm_cupy_allocator)
idx=ivf_pq.load(str(a.root/a.name/'index.bin'));c=cp.asnumpy(cp.asarray(idx.centers_padded))[:,:512];rot=cp.asnumpy(cp.asarray(idx.rotation_matrix));cr=cp.asnumpy(cp.asarray(idx.centers_rot));book=cp.asnumpy(cp.asarray(idx.pq_centers));sz=np.load(a.root/a.name/'list_sizes.npy');labels=np.flatnonzero(sz>=64)[::64]
xs=[];codes=[];labs=[]
for label in labels:
 ii=cp.asnumpy(cp.asarray(idx.list_indices(int(label),n_rows=64)));cc=cp.asnumpy(cp.asarray(idx.list_data(int(label),n_rows=64)));xs.extend(ii);codes.extend(cc);labs.extend([label]*64)
cp.cuda.runtime.deviceSynchronize();del idx
x=np.memmap('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin',dtype='f4',offset=8,shape=(10004480,512));v=np.asarray(x[xs]);codes=np.asarray(codes);labs=np.asarray(labs);M=book.shape[0];sub=512//M
residual=v-c[labs];recons=np.empty_like(v);enc=[]
for j in range(M):
 cb=book[j].T;rr=residual[:,j*sub:(j+1)*sub];recons[:,j*sub:(j+1)*sub]=cb[codes[:,j]]
 dd=((rr[:128,None,:]-cb[None,:,:])**2).sum(2);enc.extend(np.argmin(dd,axis=1)==codes[:128,j])
err=np.square(residual-recons).sum(1);energy=np.square(residual).sum(1)
meta=dict(name=a.name,samples=len(v),book_shape=book.shape,rotation_identity=bool(np.array_equal(rot,np.eye(512,dtype='f4'))),center_rot_maxdiff=float(np.max(abs(c-cr))),encoded_nearest_code_fraction=float(np.mean(enc)),reconstruction_mse_per_vector=float(np.mean(err)),residual_energy=float(np.mean(energy)),relative_quantization_error=float(np.mean(err)/np.mean(energy)),memory_peak=int(r.allocation_counts.peak_bytes))
(a.root/a.name/'codec_audit.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta))
