"""Export official encoded vectors/codebooks for independent CPU score audit."""
import socket,os,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys01' and os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
import numpy as np,cupy as cp,rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import ivf_pq
from cuvs.common import Resources
root=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');project=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03')
out=project/'ivfpq32m/decode-export-001';out.mkdir(exist_ok=False)
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),1984<<20));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
report=dict(complete=False,exports={});cp.cuda.runtime.free(0);free,total=cp.cuda.runtime.memGetInfo();context=total-free
try:
 idx=ivf_pq.load(str(root/'ivfpq32m-n65536-pq32-001/index.bin'));cp.cuda.runtime.deviceSynchronize()
 def export(name,owner):
  ai=owner.__cuda_array_interface__;shape=tuple(ai['shape']);dtype=np.dtype(ai['typestr']);original=ai.get('strides')
  # DeviceTensorView incorrectly puts DLPack element strides in CAI; correct explicitly.
  strides=None if original is None else tuple(int(v)*dtype.itemsize for v in original)
  extent=int(np.prod(shape))*dtype.itemsize if strides is None else sum((d-1)*s for d,s in zip(shape,strides))+dtype.itemsize
  memory=cp.cuda.UnownedMemory(ai['data'][0],extent,owner);view=cp.ndarray(shape,dtype=dtype,memptr=cp.cuda.MemoryPointer(memory,0),strides=strides)
  host=view.get();np.save(out/(name+'.npy'),host);report['exports'][name]=dict(shape=shape,dtype=str(dtype),original_element_strides=original,corrected_byte_strides=strides);return host
 owners=[idx.pq_centers,idx.rotation_matrix,idx.centers_rot]
 for name,owner in zip(('pq_centers','rotation_matrix','centers_rot'),owners):export(name,owner)
 gt=np.load(root/'gt32m_cuvs/strict_gt_ids_8704.npy')[4096:4128]
 cand=np.load(project/'ivfpq32m/diag-n65536-p8192-r2048-001/candidates-rep0-q4096.npz')['ids'][:32,:32]
 selected=np.unique(np.concatenate((gt.ravel(),cand.ravel())));raw=np.memmap(root/'laion32m.fbin',dtype='<f4',mode='r',offset=8,shape=(32000000,512));host=np.array(raw[selected],copy=True)
 vectors=cp.asarray(host);cp.cuda.get_current_stream().synchronize();res=Resources();ll,cc=ivf_pq.transform(idx,vectors,resources=res);res.sync();labels=ll.copy_to_host();codes=cc.copy_to_host();cp.cuda.runtime.deviceSynchronize()
 stored=np.empty_like(codes);present=np.zeros(len(selected),bool);sizes_owner=idx.list_sizes;sizes=sizes_owner.copy_to_host()
 for label in np.unique(labels):
  idowner=idx.list_indices(int(label),n_rows=int(sizes[label]));members=idowner.copy_to_host();cp.cuda.runtime.deviceSynchronize()
  chosen=np.flatnonzero(labels==label);lookup={int(v):i for i,v in enumerate(members)}
  positions=np.array([lookup.get(int(selected[j]),-1) for j in chosen]);assert (positions>=0).all(),'Actual raw vector not in transform-assigned list'
  listcodes=idx.list_data(int(label),n_rows=int(sizes[label]));cp.cuda.runtime.deviceSynchronize();unpacked=listcodes.copy_to_host();cp.cuda.runtime.deviceSynchronize();stored[chosen]=unpacked[positions];present[chosen]=True
 np.savez(out/'encoded_samples.npz',ids=selected,raw=host,labels=labels,fresh_codes=codes,stored_codes=stored,gt_ids=gt,candidate_ids=cand)
 assert present.all();report.update(complete=True,sample_count=len(selected),stored_equals_fresh=bool(np.array_equal(stored,codes)),unequal_code_bytes=int(np.count_nonzero(stored!=codes)),memory=dict(current=int(mr.allocation_counts.current_bytes),peak=int(mr.allocation_counts.peak_bytes),physical_delta=total-cp.cuda.runtime.memGetInfo()[0]-context))
 assert report['memory']['physical_delta']<=2<<30
except Exception as e:report['error']=repr(e);raise
finally:(out/'report.json').write_text(json.dumps(report,indent=2))
