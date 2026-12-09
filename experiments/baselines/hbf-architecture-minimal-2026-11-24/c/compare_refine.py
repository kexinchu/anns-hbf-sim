#!/usr/bin/env python3
"""Compute-only comparison on identical real native-PQ candidates.

This does not measure I/O or claim end-to-end throughput. Full-page supply is
measured by bench.py; this only chooses a capable final-distance implementation.
"""
import argparse,json,struct,time
from pathlib import Path
import numpy as np
import cupy as cp
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import refine
p=argparse.ArgumentParser();p.add_argument('--candidates',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--batch',type=int,default=128);a=p.parse_args()
assert not a.out.exists();a.out.mkdir(parents=True)
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),8*1024**3));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
def fbin(path):
 with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
base=fbin('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin');query=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')
ids=np.load(a.candidates)[:a.batch].astype(np.int64);B,R=ids.shape;assert R<=4096
host=np.ascontiguousarray(base[ids.ravel()]);fine=cp.asarray(host);q=cp.asarray(np.ascontiguousarray(query[a.start:a.start+B]));di=cp.asarray(ids)
packed=cp.arange(B*R,dtype=cp.int64).reshape(B,R);native_dist=cp.empty((B,10),cp.float32);native_index=cp.empty((B,10),cp.int64)
custom_dist=cp.empty((B,10),cp.float32);custom_index=cp.empty((B,10),cp.int64);all_dist=cp.empty((B,R),cp.float32)
kernel=cp.RawModule(code=Path(__file__).with_name('fine.cu').read_text(),options=('--std=c++17',)).get_function('fine_top10')
def native():
 refine(fine,q,packed,k=10,metric='sqeuclidean',distances=native_dist,indices=native_index)
 return di.ravel()[native_index]
def custom():
 kernel((B,),(256,),(fine,q,di,all_dist,custom_index,custom_dist,np.int32(R),np.int32(512)),shared_mem=R*4)
 return custom_index
native();custom();cp.cuda.runtime.deviceSynchronize()
logs=[]
for repeat in range(10):
 for name,fn in ([('native',native),('fused',custom)] if repeat%2==0 else [('fused',custom),('native',native)]):
  cp.cuda.runtime.deviceSynchronize();start=cp.cuda.Event();end=cp.cuda.Event();t=time.perf_counter_ns();start.record();out=fn();end.record();end.synchronize();elapsed=time.perf_counter_ns()-t
  logs.append(dict(repeat=repeat,name=name,wall_ms=elapsed/1e6,cuda_event_ms=cp.cuda.get_elapsed_time(start,end)))
native_ids=cp.asnumpy(native());fused_ids=cp.asnumpy(custom());cp.cuda.runtime.deviceSynchronize()
checks=[]
for i in range(min(8,B)):
 vectors=host.reshape(B,R,512)[i].astype(np.float64);dist=((vectors-np.asarray(query[a.start+i],dtype=np.float64))**2).sum(axis=1);order=np.lexsort((ids[i],dist))[:10]
 checks.append(dict(query=a.start+i,native_ids_equal=bool(np.array_equal(native_ids[i],ids[i,order])),fused_ids_equal=bool(np.array_equal(fused_ids[i],ids[i,order])),native_max_abs_distance_error=float(np.max(np.abs(cp.asnumpy(native_dist)[i]-dist[order]))),fused_max_abs_distance_error=float(np.max(np.abs(cp.asnumpy(custom_dist)[i]-dist[order])))))
assert all(x['native_ids_equal'] and x['fused_ids_equal'] for x in checks)
medians={name:float(np.median([x['wall_ms'] for x in logs if x['name']==name])) for name in ['native','fused']}
result=dict(complete=True,scope='compute-only packed same real candidate matrix, no I/O',batch=B,R=R,median_wall_ms=medians,winner=min(medians,key=medians.get),memory_peak=int(mr.allocation_counts.peak_bytes),FP64_checks=checks,times=logs)
(a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
