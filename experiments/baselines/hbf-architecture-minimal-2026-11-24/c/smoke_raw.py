#!/usr/bin/env python3
import argparse,json,struct
from pathlib import Path
import numpy as np
import cupy as cp
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from page_store import PageStore
from raw_scanner import RawScanner
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists();a.out.mkdir(parents=True)
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),8*1024**3));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
def fbin(path):
 with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
root=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24/a/shared/pq64');labels=np.load(root/'labels.npy');centers=np.load(root/'centers.npy');path='/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin';base=fbin(path);query=np.asarray(fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')[:8])
coarse=(query*query).sum(1)[:,None]+(centers*centers).sum(1)[None,:]-2*query@centers.T;routes=np.argsort(coarse,axis=1)[:,:1280]
pages=np.sort(np.random.default_rng(34).choice(len(base)//2,8192,replace=False));store=PageStore(path,pages,512,chunk_pages=1024);scanner=RawScanner(store,labels)
records=[];answers={}
for kernel in ['native','sgemm']:
 scanner.kernel=kernel
 for repeat in range(3):
  ticket=store.begin(pages);ans,dist,m=scanner.finish(ticket,query,routes);records.append(dict(kernel=kernel,repeat=repeat,**m));answers[kernel]=(ans,dist)
ids=(pages[:,None]*2+np.arange(2)).ravel();raw=np.asarray(base[ids],np.float64);checks=[]
for q in range(8):
 d=((raw-query[q].astype(np.float64))**2).sum(1);allowed=np.isin(labels[ids],routes[q]);d[~allowed]=np.inf;order=np.lexsort((ids,d))[:10]
 for k,(ans,dist) in answers.items():
  good=bool(np.array_equal(ans[q],ids[order]));err=float(np.max(np.abs(dist[q]-d[order])));checks.append(dict(query=q,kernel=k,ids_equal=good,max_abs_error=err));assert good,(k,q,ans[q],ids[order]);assert err<5e-6
result=dict(complete=True,scope='real page pipeline and FP64 correctness on fixed 8192-page subset, not full-corpus ANN recall',checks=checks,records=records,memory_peak=int(mr.allocation_counts.peak_bytes));(a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,checks=checks,memory_peak=result['memory_peak'],timings=[dict(kernel=x['kernel'],repeat=x['repeat'],scan_ms=x['scan_event_ms']) for x in records])),flush=True)
