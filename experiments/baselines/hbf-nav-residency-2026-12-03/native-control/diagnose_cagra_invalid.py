"""Frozen search payload diagnostics only; no recall scoring or parameter selection."""
import os,socket,json,threading
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1' and socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp,rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import cagra
from cuvs.common import Resources
from cagra_control import guard,monitor,mapped
import argparse
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
guard(out);stop=threading.Event();threading.Thread(target=monitor,args=(out,stop),daemon=True).start()
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),4<<30));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
idx=cagra.load('/home/kec23008/hbf-nav-residency-2026-12-03/native-control/pq128/index.bin');cp.cuda.runtime.deviceSynchronize();res=Resources();sp=cagra.SearchParams(itopk_size=1024,search_width=1,algo='multi_cta')
query=mapped('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin');rows=[]
for lo in range(4608,8704,128):
 q=cp.asarray(np.ascontiguousarray(query[lo:lo+128]));cp.cuda.get_current_stream().synchronize();dd,ii=cagra.search(sp,idx,q,1024,resources=res);res.sync();d=cp.asarray(dd).get();ids=cp.asarray(ii).get();valid=np.isfinite(d)&(ids<10004480)
 for j in np.flatnonzero(~valid.all(axis=1)):
  perm=np.lexsort((ids[j],d[j]));ordered=valid[j,perm];z=dict(query=int(lo+j),valid_candidates=int(valid[j].sum()),invalid_prefix512=int((~ordered[:512]).sum()),nonfinite_distance=int((~np.isfinite(d[j])).sum()),invalid_id=int((ids[j]>=10004480).sum()),invalid_ids=np.unique(ids[j,~valid[j]]).tolist());rows.append(z);print(json.dumps(z),flush=True)
 if not valid.all():np.savez(out/f'batch{lo}.npz',ids=ids,approx=d)
(out/'invalid.json').write_text(json.dumps(rows,indent=2));stop.set()
