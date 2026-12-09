"""True cuBLAS grouped SGEMM plus exact-shape bucketed ordinary SGEMM.
Import/--inspect does not create a CUDA context. GPU methods require explicit calls.
All matrices FP32: A C-order[M,K], B F-order[K,N], C F-order[M,N].
"""
import os
os.environ['NVIDIA_TF32_OVERRIDE']='0'
SCRATCH='/dev/shm/kec23008-anns-distance-shapes-20261119'
for key,sub in [('CUPY_CACHE_DIR','cupy-cache'),('CUDA_CACHE_PATH','cuda-cache'),('TMPDIR','tmp'),('XDG_CACHE_HOME','xdg-cache')]:
    os.environ.setdefault(key,SCRATCH+'/'+sub)
import argparse,ctypes as ct,glob,json,socket,time
from pathlib import Path

V=ct.c_void_p;I=ct.c_int;F=ct.c_float

def _library(name,subdir):
    root=Path('/home/kec23008/miniconda3/envs/gpu-anns')
    paths=sorted(root.glob(f'lib/python3.12/site-packages/nvidia/{subdir}/lib/{name}'))
    return str(paths[0]) if paths else name

def _check(status,what):
    if status:raise RuntimeError(f'{what}: status={status}; no silent fallback')

def inspect_library():
    path=_library('libcublas.so.12','cublas');lib=ct.CDLL(path)
    lib.cublasGetProperty.argtypes=[I,ct.POINTER(I)];lib.cublasGetProperty.restype=I
    versions=[]
    for enum in (0,1,2):
        v=I();_check(lib.cublasGetProperty(enum,ct.byref(v)),'cublasGetProperty');versions.append(v.value)
    return dict(library=path,cublas_property_version=versions,
        symbols={s:hasattr(lib,s) for s in ('cublasSgemmGroupedBatched','cublasSgemmGroupedBatched_v2','cublasSgemmBatched','cublasSgemm_v2','cublasGetMathMode','cublasGemmGroupedBatchedEx','cublasGemmBatchedEx','cublasGemmEx')},
        tf32_override=os.environ['NVIDIA_TF32_OVERRIDE'],scope='Host-only property/symbol inspection; no handle, CUDA context or GEMM created.')


class Plan:
    pass


class GroupedBlas:
    """One handle/stream; do not call concurrently or close before work completes."""
    def __init__(self,stream=None,precision="fp32"):
        if precision not in ("fp32","fp16_fp32"):raise ValueError("precision")
        self.precision=precision
        assert socket.gethostname().split('.')[0]=='cloudsys02','GPU methods authorized on cloudsys02 only'
        for key in ('CUPY_CACHE_DIR','CUDA_CACHE_PATH','TMPDIR','XDG_CACHE_HOME'):
            p=Path(os.environ[key]);assert str(p).startswith('/dev/shm/'),(key,str(p));p.mkdir(parents=True,exist_ok=True)
        import numpy as np
        import cupy as cp
        self.np=np;self.cp=cp;self.stream=stream or cp.cuda.Stream(non_blocking=True)
        self.device=cp.cuda.runtime.getDevice();self.lib=ct.CDLL(_library('libcublas.so.12','cublas'))
        signatures={
          'cublasCreate_v2':[ct.POINTER(V)],'cublasDestroy_v2':[V],
          'cublasSetStream_v2':[V,V],'cublasSetPointerMode_v2':[V,I],
          'cublasSetMathMode':[V,I],'cublasGetMathMode':[V,ct.POINTER(I)],
          'cublasGetVersion_v2':[V,ct.POINTER(I)],
          'cublasSgemmGroupedBatched':[V]+[V]*13+[I,V],
          'cublasSgemmBatched':[V,I,I,I,I,I,V,V,I,V,I,V,V,I,I],
          'cublasSgemm_v2':[V,I,I,I,I,I,V,V,I,V,I,V,V,I],
          'cublasGemmGroupedBatchedEx':[V,V,V,V,V,V,V,V,I,V,V,I,V,V,V,I,V,I,V,I],
          'cublasGemmBatchedEx':[V,I,I,I,I,I,V,V,I,I,V,I,I,V,V,I,I,I,I,I],
          'cublasGemmEx':[V,I,I,I,I,I,V,V,I,I,V,I,I,V,V,I,I,I,I]}
        for name,types in signatures.items():
            f=getattr(self.lib,name);f.argtypes=types;f.restype=I
        self.handle=V();_check(self.lib.cublasCreate_v2(ct.byref(self.handle)),'create')
        try:
            _check(self.lib.cublasSetStream_v2(self.handle,V(self.stream.ptr)),'set stream')
            _check(self.lib.cublasSetPointerMode_v2(self.handle,0),'host pointer mode')
            math=2 if precision=='fp32' else 16 # default math + disallow reduced-precision reduction
            _check(self.lib.cublasSetMathMode(self.handle,math),'set strict accumulation math')
            mode=I();_check(self.lib.cublasGetMathMode(self.handle,ct.byref(mode)),'get math mode')
            assert mode.value==math
            version=I();_check(self.lib.cublasGetVersion_v2(self.handle,ct.byref(version)),'version')
            self.info=dict(inspect_library(),handle_version=version.value,math_mode=mode.value,
                stream_ptr=self.stream.ptr,device=self.device,
                precision=precision,precision_scope='FP32 uses PEDANTIC_MATH=2; FP16 inputs/FP32 output use compute32F=68, math=16 (disallow reduced-precision reduction). TF32 override=0 in both; Tensor Core selection still requires profiler evidence.')
        except BaseException:
            self.lib.cublasDestroy_v2(self.handle);self.handle=None;raise

    def prepare(self,problems,alpha=1.0):
        """No matrix packing/allocating here. Retains A/B/C until plan released.
        CPU descriptor construction and device pointer allocation/upload measured
        separately. Caller accounts raw gathering, query packing and output use.
        """
        np=self.np;cp=self.cp;t=time.perf_counter_ns();problems=list(problems)
        if not problems:raise ValueError('Filter empty work explicitly; nonempty plan required')
        buckets={};cranges=[];inputs=[]
        for i,(a,b,c) in enumerate(problems):
            for j,x in enumerate((a,b,c)):
                dtype=np.float32 if self.precision=='fp32' or j==2 else np.float16
                if x.dtype!=dtype or x.ndim!=2 or x.device.id!=self.device:
                    raise ValueError('Wrong matrix dtype/dimension/device for selected precision')
            m,k=a.shape;kb,n=b.shape
            if not (m>0 and n>0 and k in (128,200) and kb==k and c.shape==(m,n)):
                raise ValueError('Require positive M,N; K128/200 and matching C[M,N]')
            if max(m,n,k)>2**31-1:raise ValueError('32-bit dimension interface')
            if not (a.flags.c_contiguous and b.flags.f_contiguous and c.flags.f_contiguous):
                raise ValueError('Expected A C-order; B/C F-order; no implicit pack or pad')
            alignment=4 if self.precision=='fp32' else 16
            if any(x.data.ptr%alignment for x in (a,b,c)):
                raise ValueError(f'Require {alignment}-byte base alignment for {self.precision}')
            buckets.setdefault((m,n,k),[]).append(i)
            cranges.append((c.data.ptr,c.data.ptr+c.nbytes))
            inputs.extend((x.data.ptr,x.data.ptr+x.nbytes) for x in (a,b))
        ordered=sorted(cranges)
        if any(b[0]<a[1] for a,b in zip(ordered,ordered[1:])):
            raise ValueError('Output matrices overlap')
        ordered_inputs=sorted(inputs);pos=0
        for lo,hi in ordered:
            while pos<len(ordered_inputs) and ordered_inputs[pos][1]<=lo:pos+=1
            if pos<len(ordered_inputs) and ordered_inputs[pos][0]<hi:
                raise ValueError('Output aliases input')
        shapes=list(buckets);order=[i for s in shapes for i in buckets[s]];g=len(shapes);p=len(order)
        arrays={name:np.asarray(vals,dtype=np.int32) for name,vals in {
            'ta':[1]*g,'tb':[0]*g,'m':[s[0] for s in shapes],
            'n':[s[1] for s in shapes],'k':[s[2] for s in shapes],
            'lda':[s[2] for s in shapes],'ldb':[s[2] for s in shapes],
            'ldc':[s[0] for s in shapes],'size':[len(buckets[s]) for s in shapes]}.items()}
        arrays['alpha']=np.full(g,alpha,np.float32);arrays['beta']=np.zeros(g,np.float32)
        pinned=cp.cuda.alloc_pinned_memory(3*p*np.dtype(np.uintp).itemsize)
        hp=np.frombuffer(pinned,dtype=np.uintp,count=3*p).reshape(3,p)
        for pos,i in enumerate(order):
            for j,x in enumerate(problems[i]):hp[j,pos]=x.data.ptr
        host_ns=time.perf_counter_ns()-t
        t=time.perf_counter_ns()
        # CuPy's context stack can restore stream 0 when the caller selected
        # this stream via .use(). Preserve the actual current stream explicitly.
        previous_stream=cp.cuda.get_current_stream()
        self.stream.use()
        try:dp=cp.empty((3,p),dtype=np.uintp)
        finally:previous_stream.use()
        start=cp.cuda.Event();end=cp.cuda.Event()
        start.record(self.stream)
        cp.cuda.runtime.memcpyAsync(dp.data.ptr,hp.ctypes.data,hp.nbytes,
                                   cp.cuda.runtime.memcpyHostToDevice,self.stream.ptr)
        end.record(self.stream);end.synchronize()
        device_ns=time.perf_counter_ns()-t
        t=time.perf_counter_ns();plan=Plan();plan.owner=self
        plan.problems=problems;plan.host_arrays=arrays;plan.host_pinned=pinned
        plan.host_pointer_array=hp;plan.device_pointer_array=dp;plan.shapes=shapes;plan.order=order
        h=lambda name:V(arrays[name].ctypes.data)
        row_bytes=p*np.dtype(np.uintp).itemsize
        da,db,dc=(dp.data.ptr+j*row_bytes for j in range(3))
        plan.grouped_args=(self.handle,h('ta'),h('tb'),h('m'),h('n'),h('k'),h('alpha'),
            V(da),h('lda'),V(db),h('ldb'),h('beta'),V(dc),h('ldc'),g,h('size'))
        atype=0 if self.precision=='fp32' else 2 # CUDA_R_32F=0 / CUDA_R_16F=2
        compute=69 if self.precision=='fp32' else 68
        plan.grouped_ex_args=(self.handle,h('ta'),h('tb'),h('m'),h('n'),h('k'),h('alpha'),
            V(da),atype,h('lda'),V(db),atype,h('ldb'),h('beta'),V(dc),0,h('ldc'),g,h('size'),compute)
        plan.bucket_calls=[];offset=0
        for j,(m,n,k) in enumerate(shapes):
            size=len(buckets[(m,n,k)]);ap=V(arrays['alpha'].ctypes.data+4*j);bp=V(arrays['beta'].ctypes.data+4*j)
            if self.precision=='fp16_fp32':
                skip=offset*np.dtype(np.uintp).itemsize
                if size==1:
                    ai,bi,ci=problems[order[offset]];fn=self.lib.cublasGemmEx
                    args=(self.handle,1,0,m,n,k,ap,V(ai.data.ptr),2,k,V(bi.data.ptr),2,k,bp,V(ci.data.ptr),0,m,68,-1)
                else:
                    fn=self.lib.cublasGemmBatchedEx
                    args=(self.handle,1,0,m,n,k,ap,V(da+skip),2,k,V(db+skip),2,k,bp,V(dc+skip),0,m,size,68,-1)
            elif size==1:
                ai,bi,ci=problems[order[offset]]
                fn=self.lib.cublasSgemm_v2
                args=(self.handle,1,0,m,n,k,ap,V(ai.data.ptr),k,V(bi.data.ptr),k,bp,V(ci.data.ptr),m)
            else:
                fn=self.lib.cublasSgemmBatched;skip=offset*np.dtype(np.uintp).itemsize
                args=(self.handle,1,0,m,n,k,ap,V(da+skip),k,V(db+skip),k,bp,V(dc+skip),m,size)
            plan.bucket_calls.append((fn,args));offset+=size
        host_ns+=time.perf_counter_ns()-t
        plan.preparation=dict(host_metadata_wall_ns=host_ns,device_metadata_wall_ns=device_ns,
            device_pointer_copy_event_span_ms=cp.cuda.get_elapsed_time(start,end),
            host_shape_array_bytes=sum(x.nbytes for x in arrays.values()),
            host_pointer_bytes=hp.nbytes,device_pointer_bytes=dp.nbytes,
            problem_count=p,shape_group_count=g,matrix_padding_elements=0,
            scope='Host segments include validation/grouping/pinned pointer staging. Device segment includes allocation, one pointer-table H2D and wait. Copy event span is a transfer envelope, not kernel time. Data packing excluded and must be separately charged.')
        return plan

    def execute(self,plan,mode='grouped'):
        if plan.owner is not self or not self.handle:raise ValueError('Wrong/closed handle')
        if mode in ('grouped','grouped_ex') and self.precision!='fp32':
            raise NotImplementedError('cuBLAS12.9 grouped Ex does not document FP16 inputs + FP32 output; use bucketed or explicit capability probe')
        if mode=='grouped':
            _check(self.lib.cublasSgemmGroupedBatched(*plan.grouped_args),'grouped SGEMM')
        elif mode=='grouped_ex':
            _check(self.lib.cublasGemmGroupedBatchedEx(*plan.grouped_ex_args),'grouped Ex')
        elif mode=='bucketed':
            for fn,args in plan.bucket_calls:_check(fn(*args),'bucketed SGEMM')
        else:raise ValueError('mode must be grouped, grouped_ex, or bucketed')

    def probe_grouped_fp16_fp32(self,plan):
        """Explicit GPU capability probe only: success still needs exact-output
        validation before use. Never changes C to FP16 or silently falls back.
        """
        if plan.owner is not self or self.precision!='fp16_fp32':raise ValueError('FP16/FP32 plan required')
        status=int(self.lib.cublasGemmGroupedBatchedEx(*plan.grouped_ex_args))
        if status==0:self.stream.synchronize()
        return dict(status=status,documented_supported=False,exact_correctness_validated=False)

    def capture(self,plan,mode='grouped',repeats=32):
        """Graph contains its own timed event nodes. Replay has no Python gaps
        between GEMMs. Reports GPU graph span, NEVER profiler kernel-only sum.
        Warmup/capture construction intentionally outside replay timing.
        """
        if repeats<1:raise ValueError('positive repeats required')
        self.execute(plan,mode);self.stream.synchronize()
        cp=self.cp;rt=ct.CDLL(_library('libcudart.so.12','cuda_runtime'))
        record=rt.cudaEventRecordWithFlags;record.argtypes=[V,V,ct.c_uint];record.restype=I
        start=cp.cuda.Event();end=cp.cuda.Event();t=time.perf_counter_ns()
        self.stream.begin_capture()
        try:
            _check(record(V(start.ptr),V(self.stream.ptr),1),'capture external start event')
            for _ in range(repeats):self.execute(plan,mode)
            _check(record(V(end.ptr),V(self.stream.ptr),1),'capture external end event')
            graph=self.stream.end_capture()
        except BaseException:
            try:self.stream.end_capture()
            except BaseException:pass
            raise
        return Captured(self,plan,graph,start,end,repeats,mode,time.perf_counter_ns()-t,rt)

    def close(self):
        if self.handle:
            self.stream.synchronize();_check(self.lib.cublasDestroy_v2(self.handle),'destroy');self.handle=None


class Captured:
    def __init__(self,owner,plan,graph,start,end,repeats,mode,capture_ns,rt):
        self.owner=owner;self.plan=plan;self.graph=graph;self.start=start;self.end=end
        self.repeats=repeats;self.mode=mode;self.capture_ns=capture_ns;self.rt=rt
    def replay(self):
        if not self.owner.handle:raise ValueError('Handle closed; retain plan/graph/input/output lifetimes')
        t=time.perf_counter_ns();self.graph.launch(self.owner.stream);self.end.synchronize()
        wall=time.perf_counter_ns()-t
        span=self.owner.cp.cuda.get_elapsed_time(self.start,self.end)
        return dict(mode=self.mode,repeats=self.repeats,graph_gpu_span_ms=span,
            graph_gpu_span_per_dispatch_ms=span/self.repeats,replay_host_wait_wall_ns=wall,
            capture_wall_ns=self.capture_ns,kernel_only_ms=None,
            scope='Timed external event nodes are inside the captured graph: no Python inter-dispatch submission gaps. GPU span includes graph scheduling/device gaps and is NOT sum of profiler kernel activities. Metadata upload/packing excluded.')


def self_test(precision="fp32"):
    """Explicit GPU work; main agent must schedule this, not --inspect."""
    import numpy as np
    import cupy as cp
    rng=np.random.default_rng(20261119);shapes=[(17,3,128),(65,7,200),(17,3,128),(3,11,200)]
    if precision=='fp16_fp32':shapes=[(m,n,128) for m,n,k in shapes]
    problems=[];references=[]
    for m,n,k in shapes:
        if precision=='fp32':
            a=rng.standard_normal((m,k)).astype('f4');b=np.asfortranarray(rng.standard_normal((k,n)).astype('f4'))
        else:
            a=rng.integers(0,256,(m,k)).astype('f2');b=np.asfortranarray(rng.integers(0,256,(k,n)).astype('f2'))
        problems.append((cp.asarray(a),cp.asarray(b,order='F'),cp.empty((m,n),dtype='f4',order='F')))
        references.append(a.astype('f8')@b.astype('f8'))
    cp.cuda.get_current_stream().synchronize()
    blas=GroupedBlas(precision=precision);plan=blas.prepare(problems);errors={};timings={}
    try:
        assert plan.preparation['shape_group_count']==3 and plan.preparation['problem_count']==4
        for mode in (('grouped','bucketed','grouped_ex') if precision=='fp32' else ('bucketed',)):
            blas.execute(plan,mode);blas.stream.synchronize()
            errors[mode]=[]
            for (_,_,out),ref in zip(problems,references):
                got=cp.asnumpy(out)
                if precision=='fp16_fp32':np.testing.assert_array_equal(got,ref)
                else:np.testing.assert_allclose(got,ref,rtol=2e-5,atol=2e-4)
                errors[mode].append(float(np.max(np.abs(got-ref))))
            graph=blas.capture(plan,mode,repeats=4);timings[mode]=graph.replay()
            for (_,_,out),ref in zip(problems,references):
                if precision=='fp16_fp32':np.testing.assert_array_equal(cp.asnumpy(out),ref)
                else:np.testing.assert_allclose(cp.asnumpy(out),ref,rtol=2e-5,atol=2e-4)
        return dict(complete=True,info=blas.info,shapes=shapes,preparation=plan.preparation,
                    max_abs_error=errors,graph_smoke=timings,scope='Tiny synthetic correctness only; not real-trace performance or strongest implementation claim.')
    finally:blas.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--inspect',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--precision',choices=['fp32','fp16_fp32'],default='fp32');ap.add_argument('--output',type=Path);args=ap.parse_args()
    if args.inspect and args.self_test:ap.error('Choose inspect or self-test')
    data=self_test(args.precision) if args.self_test else inspect_library()
    text=json.dumps(data,indent=2)
    if args.output:args.output.write_text(text+'\n')
    print(text)
