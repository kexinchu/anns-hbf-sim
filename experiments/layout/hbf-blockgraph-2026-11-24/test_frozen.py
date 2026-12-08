import sys,json,time,hashlib
from pathlib import Path
import numpy as np
import search as s
sys.path.insert(0,'/home/kec23008/hbf-gemm-sense-2026-11-23')
from model import Bank
P=Path(__file__).resolve().parent;mode=sys.argv[1];L=int(sys.argv[2]);q=np.load(P/'queries.npy');gt=np.load(P/'gt.npz')['ids'];rows=[];ans=[]
s.run(q[:8],L=32,W=8,mode=mode,r=1)
for lo in range(512,4608,64):
 a,z=s.run(q[lo:lo+64],L=L,W=8,mode=mode,r=1,trace=True);assert not z['truncated'];z['start']=lo;z['recall']=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(a,gt[lo:lo+64])]))
 bank=Bank(512,12.,3e12);clock=0.;io=0.;ends=[];flat=[];kinds=[];comp=[]
 for p in z['phases']:
  pp=np.array(p['miss_pages'],'u4');t=clock
  if len(pp):clock=bank.wait(bank.submit(pp,clock))
  io+=clock-t;clock+=p['compute_ms']+p.get('gather_ms',0.);flat.extend(pp);ends.append(len(flat));kinds.append(p['kind']);comp.append(p['compute_ms']+p.get('gather_ms',0.))
 stats=bank.stats();bank.close();assert int(stats[0])==z['miss_pages'];z['hbf_model']=dict(banks=512,sense_us=12,bandwidth_Bps=3e12,senses=int(stats[1]),bank_hits=int(stats[2]),service_ms=io,phase_serial_gpu_io_ms=clock,scope='Model only; dependent phase barriers, no speculative prefetch; CPU control omitted')
 np.savez_compressed(P/f'trace_{mode}_L{L}_{lo}.npz',pages=np.array(flat,'u4'),ends=np.array(ends,'u4'),kinds=kinds,compute_ms=comp)
 z.pop('phases');rows.append(z);ans.append(a);(P/f'test_{mode}_L{L}.json').write_text(json.dumps(rows));np.save(P/f'answers_{mode}_L{L}.npy',np.concatenate(ans));print(mode,L,lo,z['recall'],z['miss_pages'],flush=True)
print('COMPLETE',mode,L,flush=True)
