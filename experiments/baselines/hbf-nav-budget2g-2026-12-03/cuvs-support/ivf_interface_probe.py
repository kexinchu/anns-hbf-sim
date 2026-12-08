"""Separate 26.10 tensor-interface audit; guarded remote launch only."""
import os,socket,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys01' and os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
import numpy as np,cupy as cp,rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import ivf_pq
from cuvs.common import Resources
root=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');out=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03/ivfpq32m/interface-probe-001');out.mkdir(exist_ok=False)
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),1984<<20));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
cp.cuda.runtime.free(0);free,total=cp.cuda.runtime.memGetInfo();context=total-free;report=dict(complete=False)
def meta(x):
 ai=x.__cuda_array_interface__;return dict(type=str(type(x)),shape=list(ai['shape']),strides=ai.get('strides'),typestr=ai['typestr'],version=ai['version'])
try:
 idx=ivf_pq.load(str(root/'ivfpq32m-n65536-pq32-001/index.bin'));cp.cuda.runtime.deviceSynchronize()
 padded_owner=idx.centers_padded;center_owner=idx.centers;report['centers_padded']=meta(padded_owner);report['centers']=meta(center_owner)
 (out/'metadata.json').write_text(json.dumps(report,indent=2))
 centers=padded_owner.copy_to_host();cp.cuda.runtime.deviceSynchronize();assert centers.shape==(65536,520) and np.isfinite(centers[:,:512]).all();np.save(out/'coarse_centers.npy',centers[:,:512].copy())
 query=np.memmap('/home/kec23008/docker-sys/OOD-ANNS/data/LAION10M/query.10k.fbin',dtype='<f4',mode='r',offset=8,shape=(10000,512))
 q=cp.asarray(np.array(query[4096:4224],copy=True));cp.cuda.get_current_stream().synchronize();res=Resources()
 dd,ii=ivf_pq.search(ivf_pq.SearchParams(n_probes=256,lut_dtype=np.float32,internal_distance_dtype=np.float32,coarse_search_dtype=np.float32,max_internal_batch_size=32),idx,q,2048,resources=res);res.sync()
 report['distances']=meta(dd);report['neighbors']=meta(ii)
 dcp=cp.asarray(dd).get();icp=cp.asarray(ii).get();dhost=dd.copy_to_host();ihost=ii.copy_to_host();cp.cuda.runtime.deviceSynchronize()
 assert np.array_equal(dcp,dhost) and np.array_equal(icp,ihost),'output CAI vs official host copy mismatch'
 np.savez(out/'output_candidates.npz',ids=ihost,distances=dhost)
 physical=total-cp.cuda.runtime.memGetInfo()[0];assert physical-context<=2<<30
 report.update(complete=True,outputs_equal=True,memory=dict(current=int(mr.allocation_counts.current_bytes),peak=int(mr.allocation_counts.peak_bytes),physical_delta=physical-context))
except Exception as e:report['error']=repr(e);raise
finally:(out/'report.json').write_text(json.dumps(report,indent=2))
