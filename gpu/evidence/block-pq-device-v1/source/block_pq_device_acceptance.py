import sys,pathlib,json,os,subprocess,time,argparse,hashlib
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from block_pq_device import DeviceSearch
from block_pq import PQ,search
from block_search_packed import Store
p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--audit-only',action='store_true');a=p.parse_args()
root=pathlib.Path('/tmp/anns-cagra-closure-20261202');out=root/'block-pq-device-v1';out.mkdir(exist_ok=True)
u=os.environ['CUDA_VISIBLE_DEVICES']
def guard():
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 with (out/'inventory.log').open('a') as f:f.write(str(time.time())+'\n'+s)
 for line in s.splitlines():
  uuid,pid=map(str.strip,line.split(','));assert uuid!=u or int(pid)==os.getpid(),'GPU busy'
guard()
import cupy as cp
rng=np.random.default_rng(240116);checks=[]
for n in [13,61,257]:
 x=rng.integers(0,256,(n,128)).astype('float32');g=rng.integers(0,n,(n,32),dtype=np.int32);o=rng.permutation(n).astype('int32')
 codes=rng.integers(0,256,(n,16),dtype=np.uint8);cent=rng.integers(0,256,(16,256,8)).astype('float32')
 if n==61:codes.fill(0);x.fill(0);cent.fill(0) # exact and PQ ties, duplicate neighbors
 d=DeviceSearch(x,g,o,codes,cent);s=Store(x,g,o);pq=PQ(codes,cent)
 for k in [0,1,2,5]:
  for beam in [10,32,256]:
   q=x[-1].copy();ref=search(s,pq,q,beam,k,True);actual=d.search(q,beam,k,True)
   assert actual==ref,(n,k,beam,[(key,actual[key],ref[key]) for key in ref if actual[key]!=ref[key]][:1]);checks.append([n,k,beam])
 # Reject invalid configurations and non-integer query domain.
 for beam,k in [(257,0),(9,0),(32,3)]:
  try:d.search(q,beam,k)
  except AssertionError:pass
  else:raise AssertionError('invalid configuration accepted')
 bad=q.copy();bad[0]=.5
 try:d.search(bad,32,0)
 except AssertionError:pass
 else:raise AssertionError('invalid distance domain accepted')
 if n==257:
  # Deliberately wrong routing LUT must be detected by the independent CPU trace.
  d.centroids=np.zeros_like(cent)
  assert d.search(q,32,1,True)!=search(s,pq,q,32,1,True),'mutation not detected'
 del d
print('synthetic PASS',len(checks),flush=True)
(out/'synthetic.json').write_text(json.dumps(dict(cases=checks,negative=['invalid beam','invalid k','fractional coordinate','mutated PQ centroids']),indent=2))
if a.smoke:sys.exit(0)
def read(n):
 r=np.memmap('/home/kec23008/quake/data/sift/'+n,dtype='int32',mode='r');return r.reshape(-1,int(r[0])+1)[:,1:]
x=read('sift_base.fvecs').view('float32');qs=read('sift_query.fvecs').view('float32');gt=read('sift_groundtruth.ivecs')
g=np.load(root/'sift-pilot/results/graph.npy');o=np.load(root/'block-packed/order.npy');codes=np.load(root/'block-pq/codes.npy');cent=np.load(root/'block-pq/centroids.npy')
assert hashlib.sha256(g.tobytes()).hexdigest()=='5d002351ca0a847036319cafa4c150a827f79e16c1b957528b71d9fbba906fd1'
d=DeviceSearch(x,g,o,codes,cent);cpu=Store(x,g,o);old=Store(x,g,o,True);pq=PQ(codes,cent);gpq=PQ(codes,cent,True)
ids=(np.arange(128)*10000//128)[32:];expected={}
for qi in ids:
 for k in [0,1]:
  ref=search(cpu,pq,qs[qi],256,k,qi in ids[:8]);v=d.search(qs[qi].copy(),256,k,qi in ids[:8]);assert ref==v,('SIFT differential',int(qi),k)
  if a.audit_only and qi in ids[:8]:(out/f'trace-{qi}-k{k}.json').write_text(json.dumps(ref))
  ref['trace']=[];expected[int(qi),k]=ref
print('SIFT differential PASS',flush=True)
if a.audit_only:
 (out/'expected.json').write_text(json.dumps([dict(query=qi,k=k,**v) for (qi,k),v in expected.items()],indent=2));sys.exit(0)
# Exclusive host call-wall profile of old implementation; .get waits include GPU work.
class Exclusive:
 def __init__(self):self.times={};self.stack=[];self.orig=[]
 def wrap(self,obj,name,label):
  fn=getattr(obj,name);self.orig.append((obj,name,fn))
  def wrapped(*args,**kw):
   st=time.perf_counter();frame=[0.];self.stack.append(frame)
   try:return fn(*args,**kw)
   finally:
    dt=time.perf_counter()-st;self.stack.pop();self.times[label]=self.times.get(label,0)+dt-frame[0]
    if self.stack:self.stack[-1][0]+=dt
  setattr(obj,name,wrapped)
 def restore(self):
  for obj,name,fn in self.orig:setattr(obj,name,fn)
profiles=[]
for qi in ids[:8]:
 for k in [0,1]:
  prof=Exclusive()
  for obj,name,label in [(gpq,'begin','lut'),(gpq,'score','pq_route'),(old,'page','page'),(old,'score','exact_score'),(old,'neighbors','adjacency_get')]:prof.wrap(obj,name,label)
  cp.cuda.runtime.deviceSynchronize();t=time.perf_counter();v=search(old,gpq,qs[qi],256,k);cp.cuda.runtime.deviceSynchronize();elapsed=time.perf_counter()-t;prof.restore();assert v==expected[int(qi),k]
  prof.times['controller_and_other']=elapsed-sum(prof.times.values())
  v=d.search(qs[qi].copy(),256,k,profile=True);assert v==expected[int(qi),k]
  profiles.append(dict(query=int(qi),k=k,old_e2e_seconds=elapsed,old_exclusive_call_wall=prof.times,device=d.timing))
(out/'profile.json').write_text(json.dumps(profiles,indent=2))
rows=[];rng=np.random.default_rng(481)
for rep in range(3):
 guard()
 for qi in rng.permutation(ids):
  for variant in rng.permutation(4):
   k=int(variant)%2;backend='old' if variant<2 else 'device'
   cp.cuda.runtime.deviceSynchronize();t=time.perf_counter()
   v=search(old,gpq,qs[qi],256,k) if backend=='old' else d.search(qs[qi].copy(),256,k)
   cp.cuda.runtime.deviceSynchronize();elapsed=time.perf_counter()-t
   assert v==expected[int(qi),k],('measured output mismatch',qi,k,backend)
   rows.append(dict(query=int(qi),k=k,backend=backend,repeat=rep,e2e_seconds=elapsed,recall=len(set(v['answer'])&set(gt[qi,:10]))/10,**{key:v[key] for key in v if key not in ['trace','answer']}))
 guard();(out/'latency.json').write_text(json.dumps(dict(records=rows,uuid=u,hardware_latency=False,all_counters_exact=True),indent=2));print('repeat',rep,'PASS',flush=True)
