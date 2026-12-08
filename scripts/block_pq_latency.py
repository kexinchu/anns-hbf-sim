"""Paired interleaved prototype wall latency, not simulated hardware latency."""
import sys,pathlib,json,os,subprocess,time,numpy as np,argparse
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from block_search_packed import Store,search as exact_search
from block_pq import PQ,search
ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');ap.add_argument('--cpu',action='store_true');a=ap.parse_args()
root=pathlib.Path('/tmp/anns-cagra-closure-20261202');out=root/'block-pq'
u='CPU' if a.cpu else os.environ['CUDA_VISIBLE_DEVICES']
if not a.cpu:
 assert u.startswith('GPU-')
 for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines():assert line.split(',')[0].strip()!=u,'GPU busy'
import cupy as cp
def read(n):
 r=np.memmap('/home/kec23008/quake/data/sift/'+n,dtype='int32',mode='r');return r.reshape(-1,int(r[0])+1)[:,1:]
x=read('sift_base.fvecs').view('float32');qs=read('sift_query.fvecs').view('float32');gt=read('sift_groundtruth.ivecs');g=np.load(root/'sift-pilot/results/graph.npy');order=np.load(root/'block-packed/order.npy');codes=np.load(out/'codes.npy');cent=np.load(out/'centroids.npy')
selected=json.loads((out/'selection.json').read_text());target=.99 if all(any(v['target']==.99 and v['variant']==n for v in selected) for n in ['natural-k0','reordered-k0']) else .95
pruned=[v for v in selected if v['target']==target and v['k'] in [1,2]];assert pruned
best=min(pruned,key=lambda v:(v['development_rounds'],v['k']));choices=[v for v in selected if v['target']==target and (v['variant'] in ['natural-k0','reordered-k0','reordered-k5'] or v['variant']==best['variant'])]
choices.append(dict(variant='reordered-exact',layout='reordered',beam=128,k=0,target=.99))
(out/'latency-selection.json').write_text(json.dumps(choices,indent=2))
class Wire(Store):
 def __init__(self,o):
  super().__init__(x,g,o,True);self.p=subprocess.Popen([str(root/'build/graph_page_server'),'166667','8','--cuda-envelope-v1'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(out/(str(len(o))+'-wire.stderr'),'a'),text=True);assert self.p.stdout.readline().strip()=='READY 166667 8';self.wait=0.
 def page(self,kind,p):
  if ('packed',p) not in self.cache:
   t=time.perf_counter();self.p.stdin.write('FETCH '+str(p)+'\n');self.p.stdin.flush();r=self.p.stdout.readline().split();assert r[0]=='FETCHED'
   self.p.stdin.write('CONSUME 0\n');self.p.stdin.flush();r=self.p.stdout.readline().split();assert r[0]=='CONSUMED';self.wait+=time.perf_counter()-t
  return super().page(kind,p)
 def close(self):
  self.p.stdin.write('QUIT\n');self.p.stdin.flush();assert self.p.wait(timeout=30)==0
stores={};refs={};pqgpu=PQ(codes,cent,not a.cpu);pqcpu=PQ(codes,cent)
for name,o in [('natural',np.arange(len(g),dtype=np.int32)),('reordered',order)]:
 stores[name]=Wire(o) if a.wire else Store(x,g,o,not a.cpu);refs[name]=Store(x,g,o)
def run(s,pq,c,qi,trace=False):
 if c['variant']=='reordered-exact':return exact_search(s,qs[qi],c['beam'],False,trace)
 return search(s,pq,qs[qi],c['beam'],c['k'],trace)
# Warm compiled kernels and verify complete traces outside measured intervals.
for c in choices:
 v=run(refs[c['layout']],pqcpu,c,0,True);w=run(stores[c['layout']],pqgpu,c,0,True);assert v==w
ids=(np.arange(128)*10000//128)[32:];ids=ids[:16] if a.wire else ids;repeats=2 if a.wire else 3
expected={(c['variant'],int(qi)):run(refs[c['layout']],pqcpu,c,int(qi)) for c in choices for qi in ids}
def guard():
 if a.cpu:return
 snapshot=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 with (out/'latency-gpu-inventory.log').open('a') as f:f.write(str(time.time())+'\n'+snapshot)
 for line in snapshot.splitlines():
  fields=[t.strip() for t in line.split(',')]
  if fields[0]==u:assert int(fields[1])==os.getpid(),'GPU became busy'
records=[];rng=np.random.default_rng(481);guard();startall=time.perf_counter()
try:
 for rep in range(repeats):
  guard()
  for qi in rng.permutation(ids):
   for j in rng.permutation(len(choices)):
    c=choices[j];s=stores[c['layout']];(None if a.cpu else cp.cuda.runtime.deviceSynchronize());wait=getattr(s,'wait',0.);t=time.perf_counter();v=run(s,pqgpu,c,int(qi));(None if a.cpu else cp.cuda.runtime.deviceSynchronize());elapsed=time.perf_counter()-t
    assert v==expected[c['variant'],int(qi)]
    records.append(dict(variant=c['variant'],beam=c['beam'],query=int(qi),repeat=rep,e2e_seconds=elapsed,eventlab_wait_seconds=getattr(s,'wait',0.)-wait,recall=len(set(v['answer'])&set(gt[qi,:10]))/10,rounds=v['rounds'],hbf_bytes=v['hbf_bytes']))
  guard()
  (out/('cpu-latency.json' if a.cpu else ('wire-latency.json' if a.wire else 'gpu-latency.json'))).write_text(json.dumps({'records':records,'device_uuid':u,'resident_PQ_bytes':int(pqgpu.codes.nbytes),'trace_and_counts_exact':True,'hardware_latency':False,'elapsed_wall_seconds':time.perf_counter()-startall},indent=2));print('repeat',rep,'records',len(records),flush=True)
finally:
 if a.wire:
  for s in stores.values():s.close()
