"""Discriminating experiment, no model parameter fitting. Each kernel reads twice.
Compare first pass after earlier kernels vs second pass in same CTA, default/ca/cg.
"""
import argparse,pathlib,json,os,subprocess,hashlib
import numpy as np
import cupy as cp
p=argparse.ArgumentParser();p.add_argument('--micro',required=True);p.add_argument('--dataset',required=True);p.add_argument('--out',required=True);p.add_argument('--corrupt',action='store_true');a=p.parse_args()
o=pathlib.Path(a.out);o.mkdir(parents=True,exist_ok=False);mp=json.loads((pathlib.Path(a.micro)/'protocol.json').read_text());uuid=os.environ['CUDA_VISIBLE_DEVICES'];apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True);assert not any(v.split(',')[0].strip()==uuid for v in apps.splitlines())
x=np.memmap(pathlib.Path(a.dataset)/'sift_base.fvecs',dtype='int32',mode='r').reshape(-1,129)[:,1:].view('float32');ids=np.asarray(mp['training_ids'],dtype='uint32');dx=cp.asarray(np.ascontiguousarray(x));di=cp.asarray(ids);stamp=cp.empty(10,dtype='uint64');sums=cp.empty(512,dtype='float32');s=cp.cuda.Stream(non_blocking=True);cp.cuda.runtime.deviceSynchronize()
source=pathlib.Path(__file__).with_suffix('.cu').read_text();kernel=cp.RawKernel(source,'boundary',options=('--fmad=false',));kernel.max_dynamic_shared_size_bytes=66048
if a.corrupt:dx+=1;cp.cuda.runtime.deviceSynchronize()
def launch(n,w,policy):
 with s:kernel((1,),(w*32,),(dx,di,np.int32(n),np.int32(policy),stamp,sums),shared_mem=66048)
rows=[]
for w in [1,4,8]:
 for n in [1,16,32,64,128]:
  for policy in [0,1,2]:
   for _ in range(3):launch(n,w,policy)
   raw=[]
   for rep in range(5):
    launch(n,w,policy);s.synchronize();t=stamp.get().tolist();actual=sums.get().reshape(2,256)[:,:w*32].sum(axis=1,dtype='float64');expect=float(x[ids[:n]].sum(dtype='float64'));assert all(actual==expect),(w,n,policy,actual,expect)
    raw.append(dict(first_ns=t[0]*t[9]/t[8],second_ns=t[4]*t[9]/t[8],smid=[t[2],t[6]],raw=t))
   rows.append(dict(warps=w,n=n,policy=['default','ca','cg'][policy],samples=raw,first_ns=float(np.median([v['first_ns'] for v in raw])),second_ns=float(np.median([v['second_ns'] for v in raw]))))
 print(w,'PASS',flush=True)
(o/'samples.json').write_text(json.dumps(rows,indent=2));(o/'protocol.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),gpu_uuid=uuid,training_ids=ids.tolist(),checksum_checks=len(rows)*5*2,fit=False,scope='same-kernel vs cross-kernel diagnostic; same 66KiB tile; not raw cache latency'),indent=2));print('PASS',len(rows)*10,flush=True)
