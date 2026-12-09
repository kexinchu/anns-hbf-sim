import pathlib,sys,json,os,subprocess,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from block_search_packed import Store,search
root=pathlib.Path('/tmp/anns-cagra-closure-20261202');p=root/'block-packed'
u=os.environ['CUDA_VISIBLE_DEVICES'];assert u.startswith('GPU-')
for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines():
 f=line.split(',');assert f[0].strip()!=u,'device busy'
def read(n):
 r=np.memmap('/home/kec23008/quake/data/sift/'+n,dtype='int32',mode='r');return r.reshape(-1,int(r[0])+1)[:,1:].view('float32')
x=read('sift_base.fvecs');q=read('sift_query.fvecs');g=np.load(root/'sift-pilot/results/graph.npy');records=[]
for name,o in [('natural',np.arange(len(g),dtype=np.int32)),('reordered',np.load(p/'order.npy'))]:
 for block in [False,True]:
  c=Store(x,g,o);d=Store(x,g,o,True)
  for qi in [0,2500]:
   a=search(c,q[qi],64,block,True);b=search(d,q[qi],64,block,True);assert a==b
   records.append(dict(layout=name,block=block,query=qi,rounds=a['rounds']))
  del c,d
(p/'gpu-check.json').write_text(json.dumps({'exact_trace_and_counts_match':True,'cases':records,'EventLab_bridge':False,'hardware_timing':False},indent=2))
print('PASS',len(records),'CPU/CUDA traces and counts')
