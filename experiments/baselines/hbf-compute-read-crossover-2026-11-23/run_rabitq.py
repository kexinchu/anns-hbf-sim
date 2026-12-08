import os,struct,json,subprocess
from pathlib import Path
import numpy as np
P=Path('/home/kec23008/hbf-compute-read-crossover-2026-11-23');R=Path('/home/kec23008/hbf-existing-baselines-2026-11-19');D=P/'rq_pool';D.mkdir(exist_ok=True);(D/'inputs').mkdir(exist_ok=True)
for bits in [4,6]:
 if not (D/f'index_b{bits}.bin').exists():(D/f'index_b{bits}.bin').symlink_to(R/f'index_b{bits}.bin')
z=np.load('/home/kec23008/hbf-cuvs-batch-2026-11-20/queries4096.npz');q=z['queries'];v=np.zeros((len(q),201),np.float32);v[:,:200]=q
with (D/'inputs/test.fbin').open('wb') as f:f.write(struct.pack('<II',len(q),201));v.tofile(f)
rows=[]
for bits,probe,B in [(6,512,b) for b in [128,256,512,2048]]+[(4,1024,b) for b in [128,512,2048]]:
 subprocess.run([str(P/'rabitq_pool'),'test32',str(bits),'2',str(probe),str(B)],cwd=D,check=True)
 stem=D/f'test32_b{bits}/m2_p{probe}_B{B}'
 if not stem.with_suffix('.i64').exists():continue
 ans=np.fromfile(stem.with_suffix('.i64'),dtype='<i8').reshape(-1,10);rec=np.array([len(set(a)&set(b))/10 for a,b in zip(ans,z['gt'])]);t=np.genfromtxt(stem.with_suffix('.csv'),delimiter=',',names=True)
 r=dict(bits=bits,probe=probe,batch=B,recall=float(rec.mean()),good_fraction=float(np.mean(rec>=.9)),wall_ms=float(t['wall_us'].mean()/1000),producer_ms=float(t['device_us'].mean()/1000));rows.append(r);print(json.dumps(r),flush=True);(P/'rq_pool_summary.json').write_text(json.dumps(rows,indent=2))
