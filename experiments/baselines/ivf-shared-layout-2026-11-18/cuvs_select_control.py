"""Installed cuVS SelectK + exact threshold tie repair; remote query-local control."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import socket,ctypes as ct,json,time,hashlib,gc,argparse
from pathlib import Path
assert socket.gethostname()=='kexin-server'
import numpy as np,cupy as cp
from bounded_select import BoundedWorkspace,count,prefix,compact
P=Path('/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages');ROOT=Path(__file__).resolve().parent
for lib in [P/'nvidia/cuda_nvrtc/lib/libnvrtc.so.12',P/'rapids_logger/lib64/librapids_logger.so',P/'librmm/lib64/librmm.so',P/'libcuvs/lib64/libcuvs.so']:
 ct.CDLL(str(lib),mode=ct.RTLD_GLOBAL)
LIB=P/'libcuvs/lib64/libcuvs_c.so';api=ct.CDLL(str(LIB));api.cuvsGetLastErrorText.restype=ct.c_char_p
import rmm
class Device(ct.Structure):_fields_=[('type',ct.c_int),('id',ct.c_int)]
class DType(ct.Structure):_fields_=[('code',ct.c_uint8),('bits',ct.c_uint8),('lanes',ct.c_uint16)]
class Tensor(ct.Structure):_fields_=[('data',ct.c_void_p),('device',Device),('ndim',ct.c_int),('dtype',DType),('shape',ct.POINTER(ct.c_int64)),('strides',ct.POINTER(ct.c_int64)),('byte_offset',ct.c_uint64)]
class Managed(ct.Structure):_fields_=[('dl_tensor',Tensor),('manager_ctx',ct.c_void_p),('deleter',ct.c_void_p)]
for name,args in [('cuvsResourcesCreate',[ct.POINTER(ct.c_size_t)]),('cuvsResourcesDestroy',[ct.c_size_t]),('cuvsResourcesSetWorkspacePool',[ct.c_size_t,ct.c_size_t]),('cuvsStreamSet',[ct.c_size_t,ct.c_void_p]),('cuvsSelectK',[ct.c_size_t,ct.POINTER(Managed),ct.POINTER(Managed),ct.POINTER(Managed)])]:
 getattr(api,name).argtypes=args;getattr(api,name).restype=ct.c_int
def check(code):
 if code!=1:raise RuntimeError(api.cuvsGetLastErrorText())
def dl(a):
 shape=(ct.c_int64*2)(1,a.size);t=Managed(Tensor(a.data.ptr,Device(2,cp.cuda.Device().id),2,DType(2 if a.dtype==cp.float32 else 0,a.dtype.itemsize*8,1),shape,None,0),None,None);t.owner=a;t.shape_owner=shape;return t
threshold=cp.RawKernel(r'''
extern "C" __global__ void threshold(const float*v,int k,unsigned*s){__shared__ float a[256];int t=threadIdx.x;float x=0;for(int i=t;i<k;i+=256)x=fmaxf(x,v[i]);a[t]=x;__syncthreads();for(int d=128;d;d/=2){if(t<d)a[t]=fmaxf(a[t],a[t+d]);__syncthreads();}if(!t){s[0]=__float_as_uint(a[0]);s[1]=k;s[2]=0;}}
''','threshold')
def mem():
 free,total=cp.cuda.runtime.memGetInfo();pool=cp.get_default_memory_pool();return dict(free=int(free),total=int(total),cupy_used=int(pool.used_bytes()),cupy_reserved=int(pool.total_bytes()))
class Control:
 def __init__(self,x,k,stream):
  self.x=x;self.n=x.size;self.k=k;self.stream=stream;self.resource=ct.c_size_t();check(api.cuvsResourcesCreate(ct.byref(self.resource)));check(api.cuvsStreamSet(self.resource,stream.ptr));check(api.cuvsResourcesSetWorkspacePool(self.resource,0));self.values=cp.empty(k,'f4');self.indices=cp.empty(k,'i8');self.repair=BoundedWorkspace(self.n,k);self.tensors=[dl(x),dl(self.values),dl(self.indices)]
 def select(self):check(api.cuvsSelectK(self.resource,*(ct.byref(x) for x in self.tensors)))
 def fix(self):
  w=self.repair;threshold((1,),(256,),(self.values,np.int32(self.k),w.state));count((w.nb,),(256,),(self.x,np.int32(self.n),w.state,w.a,w.b));prefix((1,),(256,),(w.a,w.b,np.int32(w.nb),w.state));compact((w.nb,),(256,),(self.x,np.int32(self.n),w.state,w.a,w.b,np.int32(self.k),w.out))
 def run(self):self.select();self.fix()
 def close(self):self.stream.synchronize();check(api.cuvsResourcesDestroy(self.resource))
def measure(fn,s,repeats=7):
 times=[]
 for _ in range(repeats):
  b=cp.cuda.Event();e=cp.cuda.Event();t=time.perf_counter()
  with s:b.record();fn();e.record()
  e.synchronize();times.append(dict(cuda_ms=float(cp.cuda.get_elapsed_time(b,e)),wall_ms=(time.perf_counter()-t)*1000))
 return dict(median_cuda_ms=float(np.median([r['cuda_ms'] for r in times])),median_wall_ms=float(np.median([r['wall_ms'] for r in times])),repeats=times)
def test(name,host,k):
 assert host.dtype==np.float32 and np.isfinite(host).all() and (host>=0).all();k=min(k,len(host));s=cp.cuda.Stream(non_blocking=True);ledger=[dict(label='before',**mem())];x=cp.asarray(host);custom=BoundedWorkspace(len(host),k);original_mr=rmm.mr.get_current_device_resource();stats=rmm.mr.StatisticsResourceAdaptor(original_mr);rmm.mr.set_current_device_resource(stats);control=Control(x,k,s);cp.cuda.Device().synchronize();assert np.array_equal(cp.asnumpy(x),host);ledger.append(dict(label='fixed_buffers_upload_fenced',**mem()));expected=np.sort(np.lexsort((np.arange(len(host)),host))[:k]);graphs=[]
 with s:custom(x);control.run()
 s.synchronize();ledger.append(dict(label='after_warm_pool_highwater',**mem()));got=cp.asnumpy(control.repair.out);assert np.array_equal(np.sort(got),expected)
 values=cp.asnumpy(control.values);indices=cp.asnumpy(control.indices);assert np.all((indices>=0)&(indices<len(host)));assert np.array_equal(values,host[indices]);assert values.max()==np.partition(host,k-1)[k-1]
 row=dict(name=name,n=len(host),k=k,input_sha256=hashlib.sha256(host.tobytes()).hexdigest(),exact_repaired_set=True,cuvs_raw_values_indices_agree=True,selected_threshold_exact=True,input_bytes=x.nbytes,cuvs_output_bytes=control.values.nbytes+control.indices.nbytes,repair_workspace_bytes=control.repair.bytes,custom_workspace_bytes=custom.bytes,ledger=ledger,timings={})
 functions={'custom':lambda:custom(x),'cuvs_only':control.select,'tie_repair_only':control.fix,'cuvs_repaired':control.run}
 for key,fn in functions.items():
  with s:fn()
  s.synchronize();row['timings'][key]={'ordinary':measure(fn,s)}
  if key in ('custom','tie_repair_only'):
   with s:s.begin_capture();fn();g=s.end_capture()
   graphs.append(g);row['timings'][key]['graph']=measure(lambda:g.launch(s),s)
  else:row['timings'][key]['graph_status']='Not attempted in this fresh process; v2 demonstrated installed C API capture invalidation in RMM allocator'
  ledger.append(dict(label='after_'+key,**mem()))
  if key in ('custom','cuvs_repaired'):
   out=custom.out if key=='custom' else control.repair.out;assert np.array_equal(np.sort(cp.asnumpy(out)),expected)
 # Replay same retained buffers after all graph captures; no dangling temporary owners.
 with s:control.run()
 s.synchronize();assert np.array_equal(np.sort(cp.asnumpy(control.repair.out)),expected)
 row['terminal_exact_set']=True;row['ledger']=ledger;graphs.clear();control.close();counters=stats.allocation_counts;row['rmm_statistics']={key:int(getattr(counters,key)) for key in ('current_bytes','current_count','peak_bytes','peak_count','total_bytes','total_count')};rmm.mr.set_current_device_resource(original_mr);del control,custom,x;gc.collect();cp.get_default_memory_pool().free_all_blocks();row['after_release']=mem();return row
parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);a=parser.parse_args();dest=Path(a.output);dest.mkdir(parents=True,exist_ok=True);assert not (dest/'results.json').exists()
cases=[('ties_all',np.ones(4096,'f4'),2000),('ties_repeated',np.tile(np.arange(17,dtype='f4'),1024),2000),('extreme_finite',np.r_[np.zeros(2048,'f4'),np.full(2048,np.finfo('f4').max,'f4')],3000)]
for qi in [1793,111]:
 h=np.load(ROOT/f'resident6/cuvs_control_scores_q{qi}.npy');cases.extend([(f'q{qi}_r20000',h,20000),(f'q{qi}_r50000',h,50000)])
result=dict(scope='Query-local exact selector control using installed cuVS26.8 C API, not fullcorpus-resident8B or nativeADC pipeline. Warm timing only; all output/repair/workspace-pool retained memory charged; no CPU scalar threshold/tie repair.',library=str(LIB),library_sha256=hashlib.sha256(LIB.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=[])
for name,h,k in cases:
 row=test(name,h,k);result['rows'].append(row);(dest/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps({kk:vv for kk,vv in row.items() if kk not in ['ledger','timings']}),flush=True)
result['complete']=True;(dest/'results.json').write_text(json.dumps(result,indent=2));print('COMPLETE',flush=True)
