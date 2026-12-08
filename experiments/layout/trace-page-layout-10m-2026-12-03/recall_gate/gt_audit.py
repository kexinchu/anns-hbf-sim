from pathlib import Path
import json,time
import numpy as np
D=Path('/dev/shm/kec23008_recall_gate_20261203');P=Path('/home/kec23008/trace-page-layout-10m-2026-12-03');m=json.loads((P/'inputs.json').read_text());z=np.load(D/'training_gt_cache.npz');cache={int(i):a for i,a in zip(z['query_ids'],z['ids'])};chosen=[46232,82794,16636,4841];q=np.load(P/'train.npy',mmap_mode='r')[chosen].astype('f8');x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,m['D']))[:m['N']];t=time.monotonic();ad=np.full((4,10),-np.inf);ai=np.full((4,10),-1,'i8')
for lo in range(0,len(x),100000):
 scores=q@np.asarray(x[lo:lo+100000]).astype('f8').T;pick=np.argpartition(-scores,9,axis=1)[:,:10];dd=np.concatenate([ad,np.take_along_axis(scores,pick,1)],1);ii=np.concatenate([ai,pick+lo],1);ind=np.argsort(-dd,axis=1,kind='stable')[:,:10];ad=np.take_along_axis(dd,ind,1);ai=np.take_along_axis(ii,ind,1)
overlap=[len(set(a)&set(cache[i])) for i,a in zip(chosen,ai)];assert overlap==[10]*4
(D/'training_gt_audit.json').write_text(json.dumps(dict(queries=chosen,FP64_top10_overlap=overlap,seconds=time.monotonic()-t),indent=2));print('TRAIN_GT_AUDIT_PASS',chosen,flush=True)
