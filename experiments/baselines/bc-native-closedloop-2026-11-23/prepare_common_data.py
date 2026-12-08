#!/usr/bin/env python3
"""Freeze common real SIFT1M data/query splits and exact truth, CPU only."""
import argparse,gzip,hashlib,json,struct,socket
from pathlib import Path
import numpy as np

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def fvecs(p):
 a=np.memmap(p,dtype='<i4',mode='r');d=int(a[0]);assert len(a)%(d+1)==0
 a=a.reshape(-1,d+1);assert np.all(a[:,0]==d)
 return a[:,1:].view('<f4')
def fbin(p,a):
 with p.open('xb') as f:
  f.write(struct.pack('<II',*a.shape));np.asarray(a,dtype='<f4').tofile(f)
def truth(p,ids,dist):
 with p.open('xb') as f:
  f.write(struct.pack('<II',*ids.shape));np.asarray(ids,dtype='<u4').tofile(f);np.asarray(dist,dtype='<f4').tofile(f)

ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--trace',type=Path,required=True);ap.add_argument('--identity',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
assert not a.output.exists();a.output.mkdir(parents=True)
base=np.ascontiguousarray(fvecs(a.source/'sift_base.fvecs'));queries=np.ascontiguousarray(fvecs(a.source/'sift_query.fvecs'))
assert base.shape==(1000000,128) and queries.shape==(10000,128)
identity=json.loads(a.identity.read_text())
assert hashlib.sha256(memoryview(base)).hexdigest()==identity['base_payload_sha256']
assert hashlib.sha256(memoryview(queries)).hexdigest()==identity['query_payload_sha256']
assert np.all(base==base.astype('u1')) and np.all(queries==queries.astype('u1'))
with gzip.open(a.trace,'rt') as f:rows=json.load(f)
test=np.array([r['query_id'] for r in rows],dtype='<u4');assert len(test)==len(set(map(int,test)))==1024
remain=np.array([i for i in range(10000) if i not in set(map(int,test))],dtype='<u4')
splits={'tune':remain[:256],'cachetrain':remain[256:768],'test':test,'profile':test[:32]}
assert not set(splits['tune'])&set(test) and not set(splits['cachetrain'])&(set(test)|set(splits['tune']))
fbin(a.output/'base.fbin',base)
fbin(a.output/'queries_all.fbin',queries)
# SIFT values are integral in [0,255]. Dot products, norms and distance integers
# stay exactly representable in float32 for dimension128. Check direct int64
# distances for every retained result to catch backend/format mistakes.
norm=np.sum(base*base,axis=1,dtype='f4')
summary={}
for name,qids in splits.items():
 selected=queries[qids];fbin(a.output/f'{name}.fbin',selected);np.save(a.output/f'{name}_qids.npy',qids)
 allids=[];alld=[]
 for begin in range(0,len(selected),16):
  qb=selected[begin:begin+16]
  d=norm[None,:]+np.sum(qb*qb,axis=1,dtype='f4')[:,None]-2*(qb@base.T)
  assert d.min()>=0
  for qi,di in enumerate(d):
   # lexicographic distance/ID tie convention, including boundary ties.
   boundary=np.partition(di,99)[99];cand=np.flatnonzero(di<=boundary)
   ids=cand[np.lexsort((cand,di[cand]))[:100]].astype('<u4');ds=di[ids]
   delta=base[ids].astype('i8')-qb[qi].astype('i8')
   assert np.array_equal(np.sum(delta*delta,axis=1),ds)
   allids.append(ids);alld.append(ds)
  print(json.dumps({'split':name,'exact_queries':min(begin+16,len(selected))}),flush=True)
 allids=np.stack(allids);alld=np.stack(alld);truth(a.output/f'{name}.truth',allids,alld)
 summary[name]={'queries':len(qids),'qids':qids.tolist(),'truth_k':100}
manifest={'complete':True,'host':socket.gethostname(),'source':str(a.source),'source_files':{p.name:sha(p) for p in a.source.glob('*') if p.name in ['sift_base.fvecs','sift_query.fvecs','sift_groundtruth.ivecs']},'identity':identity,'trace_sha256':sha(a.trace),'script_sha256':sha(__file__),'metric':'exact squared L2; distance then ID tie order','splits':summary,'scope':'Frozen original SIFT1M corpus; test queries identical to old causal trace. No query overlap across tuning, cache training and test. Historical exposed cohort, not unseen new scientific holdout. Ground truth freshly computed against all1M, no subset reuse.','outputs':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in a.output.iterdir() if p.is_file()}}
(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'complete':True,'output':str(a.output)}),flush=True)
