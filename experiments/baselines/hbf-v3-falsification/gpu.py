"""Measure a certificate/rerank feedback round for each frozen real query on GPU0."""
from pathlib import Path
import struct,json,time
import numpy as np
import cupy as cp
root=Path('/mnt/nvme-pg/gc-anns-kec23008/ordinary-baselines-20261105/data')
def matrix(name):
 p=root/name
 with p.open('rb') as f: shape=struct.unpack('<II',f.read(8))
 return np.memmap(p,'<f4','r',offset=8,shape=shape)
q=matrix('test.fbin');x=matrix('train.fbin')
ids=np.load('/home/kec23008/hbf-anns-gate1-20261112/candidates-rabitq7-p1024-test.npz')['ids'][:,:32]
a=x[ids].astype('d');scale=(np.abs(a).max(2)/127).astype('f');code=np.rint(a/scale[:,:,None]).clip(-127,127).astype('b')
err=np.nextafter(np.linalg.norm(a-code*scale[:,:,None].astype('d'),axis=2).astype('f'),np.float32(np.inf))
exact=((a-q[:,None,:])**2).sum(2)
v=cp.asarray(code);sc=cp.asarray(scale);er=cp.asarray(err);qq=cp.asarray(q);xx=cp.asarray(a.astype('f'));o=cp.empty(32,cp.float64)
kernel=cp.RawKernel(r"""
extern "C" __global__ void score(const signed char*c,const float*s,const float*e,const float*q,const float*x,const int*rows,double*out,int qi,int mode){
 int j=blockIdx.x, r=rows[j], idx=qi*32+r,t=threadIdx.x; __shared__ double sm[128];double sum=0;
 for(int d=t;d<512;d+=128){double val=mode?(double)c[idx*512+d]*s[idx]:x[idx*512+d];double z=val-q[qi*512+d];sum+=z*z;}
 sm[t]=sum;__syncthreads();for(int h=64;h;h/=2){if(t<h)sm[t]+=sm[t+h];__syncthreads();}if(t==0){double lo=fmax(0.,sqrt(sm[0])-e[idx]-1e-10);out[j]=mode?lo*lo:sm[0];}
}""",'score')
def call(i,rows,mode):
 if not len(rows):return 0.,0.,np.empty(0)
 start=time.perf_counter_ns(); rr=cp.asarray(np.asarray(rows,dtype='i'));beg=cp.cuda.Event();end=cp.cuda.Event();beg.record()
 kernel((len(rows),),(128,),(v,sc,er,qq,xx,rr,o,np.int32(i),np.int32(mode)))
 end.record();res=o[:len(rows)].get(); us=(time.perf_counter_ns()-start)/1000
 return cp.cuda.get_elapsed_time(beg,end)*1000,us,res
call(0,range(32),1);call(0,range(32),0)
timings=[];lbs=[];arrivals=[]; rng=np.random.default_rng(17)
for i in range(len(q)):
 arrivals.append(time.perf_counter_ns()); ops={}
 for op in rng.permutation(['direct','anchors','bounds']):
  rows={'direct':range(32),'anchors':range(10),'bounds':range(10,32)}[op]
  ops[op]=call(i,rows,int(op=='bounds'))
 assert np.allclose(ops['direct'][2],exact[i],rtol=1e-12,atol=1e-12)
 tau=ops['anchors'][2].max();lb=ops['bounds'][2];assert (lb<=exact[i,10:]+1e-12).all()
 kept=np.where(lb<=tau+1e-10)[0]+10;ops['tail']=call(i,kept,0)
 assert np.array_equal(np.lexsort((ids[i],exact[i]))[:10],np.r_[0:10,kept][np.lexsort((ids[i,np.r_[0:10,kept]],exact[i,np.r_[0:10,kept]]))[:10]])
 timings.append([ops[z][k] for z in ('direct','anchors','bounds','tail') for k in (0,1)]);lbs.append(lb)
np.savez_compressed('feedback.npz',ids=ids,exact=exact,lb=lbs,timing=timings,observed_host_ns=arrivals)
print(cp.cuda.runtime.getDeviceProperties(0)['name'],len(q),np.median(timings,axis=0))
