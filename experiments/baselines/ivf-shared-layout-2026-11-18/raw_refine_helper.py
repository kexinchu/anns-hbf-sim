import cupy as cp,numpy as np,time
from radix_select import select
rawdist=cp.RawKernel(r'''
extern "C" __global__ void rawdist(const unsigned char*rec,const unsigned char*q,float*out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){int acc=0;for(int j=0;j<128;j++){int diff=(int)rec[i*132+4+j]-(int)q[j];acc+=diff*diff;}out[i]=(float)acc;}}
''','rawdist')
def measure(records,query,flush):
 n=len(records);pin=cp.cuda.alloc_pinned_memory(n*132);host=np.frombuffer(pin,dtype='u1',count=n*132).reshape(n,132);host[:]=records.view('u1').reshape(n,132);dev=cp.asarray(host);dq=cp.asarray(query.astype('u1'));stream=cp.cuda.Stream(non_blocking=True);dist=cp.empty(n,dtype='f4')
 def compute():
  rawdist(((n+255)//256,),(256,),(dev,dq,dist,np.int32(n)));return select(dist,10)
 out=compute();cp.cuda.Device().synchronize();cpu=((records['v'].astype('i4')-query.astype('i4'))**2).sum(1);ref=np.lexsort((np.arange(n),cpu))[:10];assert np.array_equal(np.sort(cp.asnumpy(out)),np.sort(ref));assert np.array_equal(cp.asnumpy(dist),cpu)
 rows={}
 for phase in ('h2d','compute','combined'):
  with stream:
   stream.begin_capture()
   if phase in ('h2d','combined'):cp.cuda.runtime.memcpyAsync(dev.data.ptr,host.ctypes.data,host.nbytes,cp.cuda.runtime.memcpyHostToDevice,stream.ptr)
   if phase in ('compute','combined'):out=compute()
   graph=stream.end_capture()
  graph.launch(stream);stream.synchronize();times=[]
  for repeat in range(9):
   flush+=1;cp.cuda.Stream.null.synchronize();a=cp.cuda.Event();b=cp.cuda.Event();t=time.perf_counter();a.record(stream);graph.launch(stream);b.record(stream);b.synchronize();times.append(dict(cuda_ms=float(cp.cuda.get_elapsed_time(a,b)),wall_ms=(time.perf_counter()-t)*1000))
  rows[phase]=times
  if phase!='h2d':assert np.array_equal(np.sort(cp.asnumpy(out)),np.sort(ref))
 return dict(records=n,bytes=n*132,phases=rows,exact_cpu_scores=True,exact_cpu_top10=True,tie_break='lower selected input position',top10_vector_ids=records['id'][ref].tolist())
