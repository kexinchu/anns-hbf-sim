import os,json,subprocess
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
P=Path(__file__).resolve().parent
os.environ.update(CUPY_CACHE_DIR=str(P/'cupy'),CUDA_CACHE_PATH=str(P/'cuda'))
assert not subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
import numpy as np,cupy as cp
from numeric import cpu_scores
fn=cp.RawModule(path=str(P/'resident.cubin')).get_function('page_probe');rng=np.random.default_rng(20261207);out=[]
for case in range(60):
 mode=case%4;path=[6,7,8,9][(case//4)%4];x=rng.normal(size=(12,200)).astype('f4');q=rng.normal(size=200).astype('f4');raw=np.zeros((4,1024),'u4')
 for row in range(12):raw[row//3,(row%3)*264:(row%3)*264+200]=x[row].view('u4')
 raw[:,1016:1019]=np.arange(12,dtype='u4').reshape(4,3)
 flags=rng.integers(0,2,12,dtype='u4');source=cp.asarray(raw);sm=cp.arange(4,dtype='i4');qh=cp.asarray(np.pad(q.astype('f2'),(0,8)));cache=cp.zeros((4,1024),'u4');slots=cp.full(4,-1,'i4');fg=cp.asarray(flags);scores=cp.full(12,np.nan,'f4');tasks=cp.arange(4,dtype='u4');nav=cp.empty(12,'u4');s=cp.zeros(64,'u4');pt=cp.zeros((4,5),'u8');pi=cp.zeros(4,'u4')
 fn((1,),(256,),(source,sm,qh,cache,slots,fg,scores,tasks,nav,s,pt,pi,np.int32(mode),np.int32(path)));cp.cuda.runtime.deviceSynchronize()
 got=scores.get();mask=(flags!=0) if mode==0 else np.ones(12,bool);expect=cpu_scores(x,q,False)
 assert np.allclose(got[mask],expect[mask],atol=2e-4,rtol=2e-5)
 if path%2==0:assert np.array_equal(got[mask],expect[mask])
 assert np.isnan(got[~mask]).all();assert int(s[6].get())==4 and int(s[7].get())==int(mask.sum())
 times=pt.get();assert np.all(times[:,:3]<=times[:,1:4]);out.append(dict(case=case,path=path,mode=mode,pass_=True,maxerr=float(np.max(abs(got[mask]-expect[mask]))) if mask.any() else 0))
(P/'page_probe.json').write_text(json.dumps(out,indent=2));print('PAGE PROBE PASS',len(out))
