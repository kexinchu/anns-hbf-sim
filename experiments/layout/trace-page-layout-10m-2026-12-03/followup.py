"""Frozen follow-up curves. Original outputs retained; no layout refit."""
import os,json,time,hashlib,subprocess
import numpy as np
from runner import P,Engine,summary
F=P/'followup';F.mkdir(exist_ok=True)
assert not (F/'final.json').exists()
m=json.loads((P/'inputs.json').read_text());N=m['N'];D=m['D']
rng=np.random.default_rng(20261204);seen=set()
for name in ('train','validation','test'):
 for row in np.load(P/(name+'.npy'),mmap_mode='r'):seen.add(hashlib.sha256(row.tobytes()).digest())
source='/home/kec23008/ANNS-Data/Text2Image10M/query.test.8M.fbin';shape=tuple(np.fromfile(source,'u4',count=2));raw=np.memmap(source,'f4',mode='r',offset=8,shape=shape)
qs=[];ids=[];used=set()
while len(qs)<8192:
 i=int(rng.integers(shape[0]))
 if i in used:continue
 used.add(i);row=raw[i];h=hashlib.sha256(row.tobytes()).digest()
 if h in seen:continue
 assert np.isfinite(row).all();seen.add(h);qs.append(row.copy());ids.append(i)
q=np.array(qs);np.save(F/'queries.npy',q);np.save(F/'source_rows.npy',ids)
(F/'manifest.json').write_text(json.dumps(dict(source=source,seed=20261204,calibration=4096,test=4096,exclude_previous_query_bytes=True,queries_sha256=hashlib.sha256(q.tobytes()).hexdigest(),Ls=[80,96,112,128,144,160,192,256]),indent=2))
x=np.memmap(m['base'],'f4',mode='r',shape=(25_000_000,D))[:N]
def guard():
 uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 foreign=[r for r in rows if r.split(',')[0].strip()==uuid and int(r.split(',')[1])!=os.getpid()]
 with (F/'gpu_guard.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),foreign=foreign))+'\n')
 assert not foreign,foreign
# GPU1 only; free resources before CPU search.
guard();import faiss
res=faiss.StandardGpuResources();res.setTempMemory(256*1024**2);cfg=faiss.GpuIndexFlatConfig();cfg.device=0;cfg.useFloat16=False
bd=np.full((len(q),10),-np.inf,'f4');bi=np.full((len(q),10),-1,'i8');t=time.monotonic()
for lo in range(0,N,1000000):
 guard();ix=faiss.GpuIndexFlatIP(res,D,cfg);ix.add(np.array(x[lo:lo+1000000]));ds=[];ii=[]
 for j in range(0,len(q),128):
  a,b=ix.search(q[j:j+128],10);ds.append(a);ii.append(b+lo)
 dd=np.concatenate([bd,np.concatenate(ds)],1);iid=np.concatenate([bi,np.concatenate(ii)],1);order=np.argsort(-dd,axis=1,kind='stable')[:,:10]
 bd=np.take_along_axis(dd,order,1);bi=np.take_along_axis(iid,order,1);del ix
 print('GT',lo+1000000,time.monotonic()-t,flush=True)
del res
np.savez(F/'gt.npz',ids=bi,scores=bd)
g=np.memmap(m['graph'],'u4',mode='r',shape=(N,64));e=Engine(x,g);rows=[];select={}
for name,extra in [('original',True),('graph_bnp',True),('train_paths',True),('graph_bnp',False)]:
 tag=name if extra else name+'_nodeonly';z=np.load(P/f'layout_{name}.npz');layout=(z['perm'],z['inv'],3)
 for split,start,end in [('cal',0,4096),('test',4096,8192)]:
  for L in (80,96,112,128,144,160,192,256):
   a,s,_,secs=e.run(q[start:end],layout,L=L,extra=extra)
   np.savez(F/f'{split}_{tag}_L{L}.npz',answers=a,stats=s)
   row=dict(layout=tag,split=split,L=L,**summary(a,s,bi[start:end],secs));rows.append(row);print(json.dumps(row),flush=True)
  if split=='cal':
   passing=[r for r in rows if r['layout']==tag and r['split']=='cal' and r['recall']>=.95]
   select[tag]=min(passing,key=lambda r:r['pages'])['L'] if passing else None
   (F/'selection.json').write_text(json.dumps(select,indent=2))
(F/'final.json').write_text(json.dumps(dict(rows=rows,selected=select,physical_HBF_measured=False),indent=2))
