"""Query-local CUDA cost probe; corpus residency and host encoding are not timed serving."""
import socket
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import json,time,os
import numpy as np
import cupy as cp
import faiss
from radix_select import select
from tiered_pilot_helper import process
adc=cp.RawKernel(r'''
extern "C" __global__ void adc(const unsigned char* code,const int* route,
const float* table,float* result,int n,int bits,int bytes,int ksub){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n)return;
 float sum=0;
 for(int m=0;m<8;m++){
  int bit=m*bits,byte=bit/8,shift=bit%8;
  int label=code[i*bytes+byte]>>shift;
  if(shift+bits>8)label|=code[i*bytes+byte+1]<<(8-shift);
  label&=(1<<bits)-1;
  sum+=table[(route[i]*8+m)*ksub+label];
 }
 result[i]=sum;
}''','adc')
faiss.omp_set_num_threads(6)
r=Path('/data/bigann1b-gate');out=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');centers=np.load(r/'imi-centers.npz')['centers'];meta=np.load(r/'imi-layout.npz');counts,offsets=meta['counts'],meta['offsets'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];norm=(centers**2).sum(2);q=np.memmap(r/'query.bin','u1','r',offset=8,shape=(10000,128));files=[open(r/'imi-runs/cells.bin','rb'),open(Path.home()/'bigann1b-imi-runs/cells.bin','rb')];rec=np.dtype([('id','<u4'),('v','u1',128)])
old=faiss.ProductQuantizer(128,8,4);faiss.copy_array_to_vector(np.load(r/'residual-filter-subcenters.npy').ravel(),old.centroids);models={'pq8x4':(old,50000),'pq8x6':(faiss.read_ProductQuantizer(str(out/'pq8x6.faiss')),20000)}
flush=cp.zeros(64*1024*1024,dtype='f4');results=[]
for qi in np.random.default_rng(20261118).permutation(np.arange(2000,10000))[:4]:
 z=q[qi].astype('f4');ds=[norm[j]-2*centers[j]@z[j*64:j*64+64] for j in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];route_centers=np.concatenate((centers[0,cells//1024],centers[1,cells%1024]),axis=1);codes={k:[] for k in models};raws=[];addresses=[]
 for c in cells:
  n=int(counts[c]);records=np.frombuffer(os.pread(files[c%2].fileno(),n*132,int(offsets[c])*4096),dtype=rec);raws.append(records);addresses.append(np.uint64(c%2)*np.uint64(1<<50)+np.uint64(offsets[c])*np.uint64(4096)+np.arange(n,dtype='uint64')*132);v=records['v'].astype('f4');v-=np.concatenate((centers[0,c//1024],centers[1,c%1024]))
  for key,(pq,_) in models.items():codes[key].append(pq.compute_codes(v))
 results.extend(process(qi,z,codes,raws,addresses,cells,route_centers,models,counts,starts,adc,flush))
 (out/'tiered_pilot.json').write_text(json.dumps(dict(scope='Four diagnostic queries only; weak4Bresident -> external6B selectedcode rescore or dense6B stream; devicephase costs separately measured; actualcodepage model required,6Bcorpus notresident; hostencoding/gather excluded',rows=results),indent=2));print(qi,flush=True)
