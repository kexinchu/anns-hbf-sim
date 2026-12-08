import os,subprocess,json
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
P=Path(__file__).resolve().parent
UUID='GPU-513bd779-a9a3-bcfc-e831-b41f91b87b80'
def guard():
 for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines():
  u,p=line.split(',');assert u.strip()!=UUID or int(p)==os.getpid(),line
guard()
import numpy as np
import cupy as cp

def cpu_scores(x,q,half):
 # Emulate each lane's independent chains, then the warp butterfly reduction.
 n=len(x);x=x.astype('f2').astype('f8');q=q.astype('f2').astype('f8');q=np.broadcast_to(q,x.shape)
 acc=np.zeros((n,32,2),'f2' if half else 'f4')
 for k in range(4):
  j=np.arange(64)+k*64;valid=j<200
  prod=np.zeros((n,64),'f8');prod[:,valid]=x[:,j[valid]]*q[:,j[valid]]
  acc=(acc.astype('f8')+prod.reshape(n,32,2)).astype(acc.dtype)
 s=(acc[:,:,0].astype('f4')+acc[:,:,1].astype('f4')).astype('f4')
 for delta in [16,8,4,2,1]:
  old=s.copy();s[:,:32-delta]=old[:,:32-delta]+old[:,delta:]
 return s[:,0]

if __name__=='__main__':
 rng=np.random.default_rng(421);B=128
 x=rng.normal(0,.3,(B,12,200)).astype('f2');q=rng.normal(0,.3,(B,200)).astype('f2')
 x[:4]=0;x[4:8]=1;q[4:8]=1;x[8:12,:,::2]=1;x[8:12,:,1::2]=-1;q[8:12]=1
 x[12:16]=64;q[12:16]=64
 cache=np.zeros((B*4,1024),'u4');h=cache.view('f2');slots=np.arange(B*4,dtype='i4').reshape(B,4)[:,::-1].copy()
 for b in range(B):
  for row in range(12):h[slots[b,row//3],(row%3)*528:(row%3)*528+200]=x[b,row]
 enabled=np.zeros((B,16),'i4');enabled[:,:12]=(rng.random((B,12))>.2);enabled[:16,:12]=1
 enabled[0,:]=0;enabled[16:20,6:12]=0;enabled[20:24,:6]=0;enabled[24:28,3:12]=0;enabled[28:32,:]=0;enabled[28:32,0]=1
 args=[cp.asarray(z) for z in [cache,slots,enabled,q]];out=cp.zeros((B,16),'f4')
 mod=cp.RawModule(path=str(P/'resident.cubin'));fn=mod.get_function('score_probe');rows=[];raw_scores={}
 exact=np.sum(x.astype('f8')*q[:,None,:].astype('f8'),axis=2)
 for path in [0,1,3,4,5]:
  name=['ffma','mma','half2','split2','split4','candidate2'][path]
  guard();fn((B,),(256,),(*args,out,np.int32(path)));cp.cuda.runtime.deviceSynchronize();got=out.get()[:,:12];mask=enabled[:,:12].astype(bool)
  ref=cpu_scores(x.reshape(-1,200),np.repeat(q,12,axis=0),path==2).reshape(B,12)
  if path==0:assert np.array_equal(got[mask],ref[mask]),(name,np.max(np.abs(got[mask]-ref[mask])))
  else:assert np.allclose(got[mask],exact[mask],rtol=2e-5,atol=2e-5),(name,np.max(np.abs(got[mask]-exact[mask])))
  assert np.isfinite(got[mask]).all();assert np.all(got[~mask]==0)
  raw_scores[name]=got.copy();raw_scores[name+'_cpu_emulation']=ref.copy()
  rows.append(dict(path=name,pass_=True,active_scores=int(mask.sum()),max_abs_error_fp64=float(np.max(np.abs(got[mask]-exact[mask]))),max_abs_error_cpu_emulation=float(np.max(np.abs(got[mask]-ref[mask])))))
 np.savez_compressed(P/'numeric_raw.npz',x=x,q=q,enabled=enabled,reference_fp64=exact,**raw_scores)
 (P/'numeric.json').write_text(json.dumps(rows,indent=2));print(rows);guard()
