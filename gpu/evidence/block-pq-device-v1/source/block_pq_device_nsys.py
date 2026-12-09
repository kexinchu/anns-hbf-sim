"""Separate two-query profiler diagnostic; never feeds the latency estimator."""
import pathlib,sys,os,subprocess,argparse
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
p=argparse.ArgumentParser();p.add_argument('backend',choices=['old','device']);a=p.parse_args()
u=os.environ['CUDA_VISIBLE_DEVICES']
for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines():assert line.split(',')[0].strip()!=u or int(line.split(',')[1])==os.getpid(),'GPU busy'
import cupy as cp
from block_pq_device import DeviceSearch
from block_pq import PQ,search
from block_search_packed import Store
root=pathlib.Path('/tmp/anns-cagra-closure-20261202')
def read(n):
 r=np.memmap('/home/kec23008/quake/data/sift/'+n,dtype='int32',mode='r');return r.reshape(-1,int(r[0])+1)[:,1:].view('float32')
x=read('sift_base.fvecs');qs=read('sift_query.fvecs');g=np.load(root/'sift-pilot/results/graph.npy');o=np.load(root/'block-packed/order.npy');codes=np.load(root/'block-pq/codes.npy');cent=np.load(root/'block-pq/centroids.npy')
if a.backend=='old':
 s=Store(x,g,o,True);pq=PQ(codes,cent,True)
 def run(q,k):return search(s,pq,q,256,k)
else:
 s=DeviceSearch(x,g,o,codes,cent)
 def run(q,k):return s.search(q.copy(),256,k)
for k in [0,1]:run(qs[0],k)
cp.cuda.runtime.deviceSynchronize();cp.cuda.profiler.start()
for k in [0,1]:
 cp.cuda.nvtx.RangePush(a.backend+'-k'+str(k));run(qs[2500],k);cp.cuda.runtime.deviceSynchronize();cp.cuda.nvtx.RangePop()
cp.cuda.profiler.stop()
