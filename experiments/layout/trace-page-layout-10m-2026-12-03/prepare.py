import os,json,time,hashlib,subprocess
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
OLD=Path('/home/kec23008/hbf-blockgraph-2026-11-24')
N=10_000_000;D=200
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  while b:=f.read(16<<20):h.update(b)
 return h.hexdigest()
assert sha(OLD/'graph.u32')==json.loads((OLD/'build_complete.json').read_text())['graph_sha256']
graph=np.memmap(OLD/'graph.u32',dtype='u4',mode='r',shape=(N,64))
assert graph.max()<N
seen=set();splits={};sources={}
for name,fn,start,count in [('train','query.train.2M.fbin',0,100000),('validation','query.test.8M.fbin',100000,512),('test','query.test.8M.fbin',100512,2048)]:
 path=Path('/home/kec23008/ANNS-Data/Text2Image10M')/fn
 header=np.fromfile(path,dtype='u4',count=2);assert header[1]==D
 raw=np.memmap(path,dtype='f4',mode='r',offset=8,shape=tuple(header))
 out=[];ids=[]
 for i in range(start,len(raw)):
  row=raw[i];h=hashlib.sha256(row.tobytes()).digest()
  if h in seen:continue
  assert np.isfinite(row).all();seen.add(h);out.append(row.copy());ids.append(i)
  if len(out)==count:break
 assert len(out)==count
 a=np.array(out);np.save(P/(name+'.npy'),a);np.save(P/(name+'_rows.npy'),np.array(ids))
 splits[name]=a;sources[name]=dict(source=str(path),first_row=ids[0],last_row=ids[-1],count=count,sha256=sha(P/(name+'.npy')))
 print('SPLIT',name,count,flush=True)
manifest=dict(N=N,D=D,degree=64,metric='inner_product',base='/dev/shm/hbf_gemm25m_base.f32',base_scope='first10M of verified archived official25M prefix',graph=str(OLD/'graph.u32'),graph_sha256=sha(OLD/'graph.u32'),splits=sources,disjoint_unique_query_hashes=len(seen),query_provenance='archived split files, not newly certified official query distribution',new_graph_build=False)
(P/'inputs.json').write_text(json.dumps(manifest,indent=2))
# Exhaustive GPU FP32 GT. GPU1 only; GPU0 is occupied by another workload.
import faiss
def gpu_guard():
 uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 foreign=[row for row in rows if row.split(',')[0].strip()==uuid and int(row.split(',')[1])!=os.getpid()]
 with (P/'gpu_guard.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),pid=os.getpid(),foreign=foreign))+'\n')
 if foreign:raise RuntimeError('GPU1 acquired by another process; stopping our preparation: '+str(foreign))
gpu_guard()
q=np.concatenate([splits['validation'],splits['test']]);base=np.memmap(manifest['base'],dtype='f4',mode='r',shape=(25_000_000,D))[:N]
r=faiss.StandardGpuResources();r.setTempMemory(256*1024**2)
cfg=faiss.GpuIndexFlatConfig();cfg.device=0;cfg.useFloat16=False
bestd=np.full((len(q),10),-np.inf,'f4');besti=np.full((len(q),10),-1,'i8');t=time.time()
for lo in range(0,N,1000000):
 gpu_guard()
 ix=faiss.GpuIndexFlatIP(r,D,cfg);ix.add(np.array(base[lo:lo+1000000]));ds=[];ids=[]
 for k in range(0,len(q),128):
  dd,ii=ix.search(q[k:k+128],10);ds.append(dd);ids.append(ii+lo)
 ds=np.concatenate([bestd,np.concatenate(ds)],1);ids=np.concatenate([besti,np.concatenate(ids)],1)
 order=np.argsort(-ds,axis=1,kind='stable')[:,:10];bestd=np.take_along_axis(ds,order,1);besti=np.take_along_axis(ids,order,1);del ix
 print('GT',lo+1000000,time.time()-t,flush=True)
np.savez(P/'gt.npz',ids=besti,scores=bestd)
(P/'gt.json').write_text(json.dumps(dict(seconds=time.time()-t,method='FP32 GPU exhaustive chunked flat IP, no float16',queries=len(q),N=N,sha256=sha(P/'gt.npz')),indent=2))
