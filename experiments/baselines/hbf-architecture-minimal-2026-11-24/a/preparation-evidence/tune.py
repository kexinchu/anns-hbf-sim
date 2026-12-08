#!/usr/bin/env python3
"""Native GPU IVF-PQ tuning; FP64 rerank only checks candidate quality here."""
import argparse,json,time,struct,gc,hashlib
from pathlib import Path
import numpy as np
import cupy as cp
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import ivf_pq
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--pq',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--nq',type=int,default=512);p.add_argument('--index-name');p.add_argument('--probes',default='64,128,256,512,1024');p.add_argument('--width',type=int,default=512);a=p.parse_args();assert not a.out.exists();a.out.mkdir(parents=True)
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),8*1024**3));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
def mat(path):
 with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
base=mat('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin');q=np.ascontiguousarray(mat('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')[:a.nq]);gt=np.load('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy')[:a.nq,:10]
index=ivf_pq.load(str(a.root/(a.index_name or f'pq{a.pq}')/'index.bin'));cp.cuda.runtime.deviceSynchronize();index_live=mr.allocation_counts.current_bytes
rows=[];rates=[x for x in [32,64,128,256,512,1024,2048,4096] if x<=a.width];all_np=[int(x) for x in a.probes.split(',')]
def recall(ids):return float(np.mean([len(set(x)&set(y))/10 for x,y in zip(ids,gt)]))
for npb in all_np:
 for lut in ['float32','float16']:
  ids=np.empty((len(q),a.width),np.int64);pd=np.empty((len(q),a.width),np.float32);times=[]
  sp=ivf_pq.SearchParams(n_probes=npb,lut_dtype=getattr(np,lut),internal_distance_dtype=np.float32,coarse_search_dtype=np.float32,max_internal_batch_size=16)
  for lo in range(0,len(q),32):
   dq=cp.asarray(q[lo:lo+32]);st,en=cp.cuda.Event(),cp.cuda.Event();st.record();dd,ii=ivf_pq.search(sp,index,dq,a.width);en.record();en.synchronize();times.append(cp.cuda.get_elapsed_time(st,en));ids[lo:lo+len(dq)]=cp.asnumpy(cp.asarray(ii));pd[lo:lo+len(dq)]=cp.asnumpy(cp.asarray(dd));del dq,dd,ii;gc.collect()
  assert np.all((ids>=0)&(ids<len(base))) and all(len(set(r))==a.width for r in ids)
  sort=np.lexsort((ids,pd),axis=1);ids=np.take_along_axis(ids,sort,axis=1);pd=np.take_along_axis(pd,sort,axis=1)
  exact=np.empty_like(pd,dtype=np.float64)
  for lo in range(0,len(q),16):exact[lo:lo+16]=np.square(np.asarray(base[ids[lo:lo+16]],dtype='f8')-q[lo:lo+16,None,:].astype('f8')).sum(axis=2)
  rr=[]
  for R in rates:
   ix=np.lexsort((ids[:,:R],exact[:,:R]),axis=1)[:,:10];ans=np.take_along_axis(ids[:,:R],ix,axis=1);rr.append(dict(R=R,recall=recall(ans),mean_unique_logical_pages=float(np.mean([len(np.unique(x//2)) for x in ids[:,:R]]))))
  prefix=f'np{npb}-{lut}';np.save(a.out/(prefix+'-candidates.npy'),ids);np.save(a.out/(prefix+'-approx_distances.npy'),pd)
  row=dict(pq=a.pq,nprobe=npb,lut=lut,nq=len(q),native_search_ms=sum(times),resident_recall=recall(ids[:,:10]),refinement_quality=rr,index_live_bytes=int(index_live),peak_bytes=int(mr.allocation_counts.peak_bytes),source='native cuVS search, FP64 CPU rerank quality only; not endpoint performance')
  rows.append(row);(a.out/'rows.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(row),flush=True)
  if lut=='float16' and max(x['recall'] for x in rr)>=.965:break
 if max(x['recall'] for x in rr)>=.965:break
(a.out/'complete.json').write_text(json.dumps(dict(complete=True,rows=len(rows),queries=list(range(a.nq)),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
