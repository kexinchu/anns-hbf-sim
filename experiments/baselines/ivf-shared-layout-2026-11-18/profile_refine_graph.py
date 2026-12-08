from pathlib import Path
import numpy as np,cupy as cp,json
R=Path(__file__).resolve().parent;D=R/'refine_inputs';q=np.load(D/'queries.npy')
exec((R/'fused_kernel_fragment.txt').read_text())
rows=[];stream=cp.cuda.Stream(non_blocking=True)
for f in sorted(D.glob('*_vectors.npy')):
 name=f.stem[:-8];B=int(name.split('_b')[-1]);x=np.load(f);N,K,d=x.shape
 pin=cp.cuda.alloc_pinned_memory(B*K*d*4);host=np.frombuffer(pin,dtype=np.float32,count=B*K*d).reshape(B,K,d);np.copyto(host,x[:B])
 pout=cp.cuda.alloc_pinned_memory(B*10*4);out=np.frombuffer(pout,dtype=np.int32,count=B*10).reshape(B,10)
 dev=cp.asarray(host);dq=cp.asarray(q[:B]);top=cp.empty((B,10),dtype=cp.int32);kernel((B,),(256,),(dev,dq,top,K,d));cp.cuda.Device().synchronize()
 row=dict(name=name,batch=B,width=K)
 for phase in ('h2d','compute','d2h','pipeline'):
  with stream:
   stream.begin_capture()
   for i in range(100):
    if phase in ('h2d','pipeline'):cp.cuda.runtime.memcpyAsync(dev.data.ptr,host.ctypes.data,host.nbytes,cp.cuda.runtime.memcpyHostToDevice,stream.ptr)
    if phase in ('compute','pipeline'):kernel((B,),(256,),(dev,dq,top,K,d))
    if phase in ('d2h','pipeline'):cp.cuda.runtime.memcpyAsync(out.ctypes.data,top.data.ptr,out.nbytes,cp.cuda.runtime.memcpyDeviceToHost,stream.ptr)
   graph=stream.end_capture();graph.launch(stream);stream.synchronize();times=[]
   for repeat in range(5):
    start=cp.cuda.Event();end=cp.cuda.Event();start.record(stream);graph.launch(stream);end.record(stream);end.synchronize();times.append(cp.cuda.get_elapsed_time(start,end)*1000/100)
  row[phase+'_device_us_median']=float(np.median(times))
 rows.append(row);print(row,flush=True)
(R/'gpu_refine_graph_profile.json').write_text(json.dumps(dict(scope='CUDA graph 100 identical batches per replay,5timed repeats,first validation batch per size. Event timing amortizes Python. Fixed pinned inputs, no CPU gather/querycopy/HBF; lower-bound device-stage throughput not end-to-end query latency.',rows=rows),indent=2))
