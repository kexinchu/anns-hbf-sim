import socket,json,time
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
P=Path(__file__).resolve().parent;t=time.time();base=np.memmap('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin',mode='r',offset=8,dtype='f4',shape=(10004480,512));q=np.memmap('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin',mode='r',offset=8,dtype='f4',shape=(10000,512))[4608:8704];ids=np.load(P/'test_gt_exhaustive_top100.npz')['ids'];threshold=np.empty(len(q),'f8');wide=[]
for lo in range(0,len(q),64):
 x=np.asarray(base[ids[lo:lo+64]],dtype='f8');qq=np.asarray(q[lo:lo+64],dtype='f8');d=np.sort(np.sum((x-qq[:,None,:])**2,axis=2),axis=1);threshold[lo:lo+len(d)]=d[:,9];wide.extend((np.flatnonzero(d[:,9]==d[:,99])+lo).tolist())
np.save(P/'test_gt_fp64_distance10.npy',threshold)
less=np.zeros(len(wide),'i8');equal=np.zeros(len(wide),'i8');lowest=[[] for _ in wide];chosen_q=np.asarray(q[wide],dtype='f8')
for lo in range(0,len(base),65536):
 x=np.asarray(base[lo:lo+65536],dtype='f8')
 for j,qi in enumerate(wide):
  d=np.sum((x-chosen_q[j])**2,axis=1);less[j]+=int(np.sum(d<threshold[qi]));equal[j]+=int(np.sum(d==threshold[qi]));sel=np.flatnonzero(d<=threshold[qi]);pairs=lowest[j]+[(float(d[k]),int(lo+k)) for k in sel];pairs.sort();lowest[j]=pairs[:10]
 if lo%1048576==0:print('SCANNED',lo,flush=True)
rows=[dict(query_row=4608+int(qi),threshold=float(threshold[qi]),global_fp64_below_threshold=int(less[j]),global_fp64_equal_threshold=int(equal[j]),canonical_fp64_top10_ids=[x[1] for x in lowest[j]],canonical_fp64_top10_distances=[x[0] for x in lowest[j]],threshold_is_global_top10=bool(less[j]<10 and less[j]+equal[j]>=10)) for j,qi in enumerate(wide)]
z=dict(complete=True,seconds=time.time()-t,scope='Entire corpus CPU FP64 threshold scan only for 3 top100-boundary-tied queries; other queries retain exhaustive FP32 top100 with candidate FP64 rerank. Primary strict-ID ground truth left unchanged.',rows=rows)
(P/'gt_global_tie_audit.json').write_text(json.dumps(z,indent=2));print(json.dumps(z),flush=True)
