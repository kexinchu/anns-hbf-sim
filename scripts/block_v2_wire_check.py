"""Functional EventLab completion gating, no GPU timing or speedup claims."""
import pathlib,sys,numpy as np,subprocess,json,os
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from block_search_v2 import Store,search
root=pathlib.Path('/tmp/anns-cagra-closure-20261202');out=root/'block-v2'
u=os.environ['CUDA_VISIBLE_DEVICES']
for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines():assert line.split(',')[0].strip()!=u,'GPU busy'
def read(n):
 r=np.memmap('/home/kec23008/quake/data/sift/'+n,dtype='int32',mode='r');return r.reshape(-1,int(r[0])+1)[:,1:].view('float32')
x=read('sift_base.fvecs');qs=read('sift_query.fvecs');g=np.load(root/'sift-pilot/results/graph.npy');o=np.load(out/'order.npy')
class Wire(Store):
 def __init__(self):
  super().__init__(x,g,o,True);self.p=subprocess.Popen([str(root/'build/graph_page_server'),'156250','8','--cuda-envelope-v1'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(out/'wire.stderr','w'),text=True);assert self.p.stdout.readline().strip()=='READY 156250 8';self.fetch=0
 def page(self,kind,p):
  if (kind,p) not in self.cache:
   ident=p+(125000 if kind=='adj' else 0)
   self.p.stdin.write('FETCH '+str(ident)+'\n');self.p.stdin.flush();a=self.p.stdout.readline().split();assert a[0]=='FETCHED' and int(a[2])==1
   self.p.stdin.write('CONSUME 0\n');self.p.stdin.flush();b=self.p.stdout.readline().split();assert b[0]=='CONSUMED';self.fetch+=1
  return super().page(kind,p)
w=Wire()
try:
 a=search(Store(x,g,o),qs[2500],16,True,True);b=search(w,qs[2500],16,True,True);assert a==b and w.fetch==a['adj_reads']+a['vec_reads']
 (out/'wire-check.json').write_text(json.dumps({'CPU_CUDA_trace_equal':True,'HBF_completion_gated':True,'page_fetches':w.fetch,'rounds':b['rounds'],'query':2500,'beam':16,'payload_sidecar':True,'GPU_service_time_not_modeled':True,'hardware_performance':False},indent=2))
finally:
 w.p.stdin.write('QUIT\n');w.p.stdin.flush();assert w.p.wait(timeout=30)==0
