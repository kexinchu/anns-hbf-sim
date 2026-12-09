"""Independent page/bank invariant audit, remote execution only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import socket
assert socket.gethostname().startswith('cloudsys01')
from pathlib import Path
import numpy as np,json,hashlib
r=Path('/home/kec23008/ivf-shared-layout-2026-11-18/t2i');train=np.load(r/'gpu_t2i_train_p256_r1024.npz')['ids'];report={'train_queries':len(train),'train_width':train.shape[1],'maps':{},'native_validation_set_equivalence':{}}
for name in ['recursive_geometry','query_metric']:
 old=np.load(r/'metric_layouts'/f'{name}.npy');n=int(old.max())+1;assert np.all(np.bincount(old)==5)
 order=np.argsort(old,kind='stable');touched=np.zeros(n,dtype=bool)
 for lo in range(0,len(train),256):touched[old[train[lo:lo+256]].ravel()]=True
 for suffix in ['trainedbank','randomval']:
  path=r/'layouts_mapped'/f'{name}_{suffix}.npy';new=np.load(path);blocks=new[order].reshape(n,5);assert np.all(blocks==blocks[:,0,None]);physical=blocks[:,0]
  assert np.array_equal(np.sort(physical),np.arange(n));assert np.all(np.bincount(new)==5)
  assert np.array_equal(np.bincount(physical%256,minlength=256),np.bincount(np.arange(n)%256,minlength=256))
  unchanged=int(np.sum(physical[~touched]==np.flatnonzero(~touched)))
  quota=bool(np.array_equal(np.bincount(physical[touched]%256,minlength=256),np.bincount(np.flatnonzero(touched)%256,minlength=256)))
  if suffix=='trainedbank':assert unchanged==int((~touched).sum()) and quota
  report['maps'][name+'_'+suffix]={'full_pages':n,'capacity':5,'singlecopy_and_page_membership_preserved':True,'global_bank_quota_preserved':True,'training_touched_pages':int(touched.sum()),'unseen_pages':int((~touched).sum()),'unseen_pages_unchanged':unchanged,'touched_bank_quota_preserved':quota,'array_sha256':hashlib.sha256(new.tobytes()).hexdigest(),'file_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
for op,filename in [('p128_r2048','validation_trace.npz'),('p256_r1024','validation_p256_r1024_trace.npz')]:
 cpu=np.sort(np.load(r/filename)['ids'],axis=1)
 for batch in (1,32,128):
  gpu=np.sort(np.load(r/f'gpu_t2i_{op}_b{batch}_candidates.npz')['ids'],axis=1)
  report['native_validation_set_equivalence'][op+f'_b{batch}']={'rows':len(cpu),'same_shape':bool(cpu.shape==gpu.shape),'equal_candidate_sets':int(np.all(cpu==gpu,axis=1).sum()) if cpu.shape==gpu.shape else None}
(r/'bank_maps_independent_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
