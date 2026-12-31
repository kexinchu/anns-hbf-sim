"""Lazy binding for the pinned native scan + its sparse mapped cold-page ring."""
import ctypes as C
import json
import hashlib
import os
import subprocess
from pathlib import Path
from time import perf_counter_ns
import cupy as cp
import numpy as np
try:
    from .kernel_build import ORIG, OUT, SRC, build
except ImportError:
    from kernel_build import ORIG, OUT, SRC, build

def source():
    # Splice the literal short scoring loop and the real argument structure
    # from the pinned TU used to build the native control. Omit only the unused
    # long-code branch of the original compile-time WithEx=false specialization.
    common=(ORIG/'searcher_gpu_common_256.cuh').read_text()
    params=common.split('struct ComputeInnerProductsKernelParams {',1)[1].split('\n};',1)[0]
    src=(ORIG/'query_256.cu').read_text()
    body=src.split('void computeInnerProductsWithBitwise(const ComputeInnerProductsKernelParams params)\n{',1)[1].split('// Unified kernel template using BlockSort.',1)[0]
    head=body.split('  if constexpr (WithEx) {',1)[0]
    mid=body.split('  const size_t short_code_length',1)[1].split('  if constexpr (WithEx) {',1)[0]
    short=body.split('  } else {\n    float q_k1xsumq',1)[1].split('\n  }\n}',1)[0]
    anchor='params.d_topk_pids[output_offset + vec_idx] = params.d_pids[global_vec_idx];'
    assert short.count(anchor)==1
    short=short.replace(anchor,anchor+'\n      maybe_publish(params.d_topk_dists[output_offset + vec_idx], params.d_pids[global_vec_idx], query_idx, state, events, gate, batch);')
    return ('typedef unsigned uint32_t; typedef unsigned char uint8_t; typedef unsigned PID; typedef unsigned short lut_dtype;\n'
            'struct ClusterQueryPair {int cluster_idx,query_idx;};\n'
            'struct IVFGPU {struct GPUClusterMeta {size_t num,iter,remain,start_index;};};\n'
            'struct ComputeInnerProductsKernelParams {'+params+'\n};\n'
            +(SRC/'kernel_publish.cuh').read_text()
            +'\nextern "C" __global__ void delta_short(ComputeInnerProductsKernelParams params, unsigned* state, PageEvent* events, float gate, unsigned batch){\n'
            +head+'  const size_t short_code_length'+mid+'  float q_k1xsumq'+short+'\n}\n')

event_type=np.dtype([('page','<u4'),('pid','<u4'),('score','<f4'),('epoch','<u4'),('ready_ns','<u8')],align=True)

class NativeDelta:
    def __init__(self,batch=4, *, gate=None, audit=False, small=False, no_publish=False, fast_reset=False,nvcc=False,epilogue=False,release=True,cta_commit=False):
        if batch<1 or batch&(batch-1):
            raise ValueError('batch must be a power of two')
        self.batch=batch
        self.fast_reset=fast_reset
        self.library=build(small=small,fast_reset=fast_reset)
        cal=OUT/'calibration.json'
        if not cal.exists():
            cal=OUT/'calibration_cpu.json'
        self.gate=json.loads(cal.read_text())['gate'] if gate is None else float(gate)
        self.lib=C.CDLL(str(self.library))
        self.lib.delta_bind.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_float,C.c_int]
        self.lib.delta_enable.argtypes=[C.c_int]
        self.lib.delta_hit_count.restype=C.c_ulonglong
        code=source()
        if fast_reset:
            code=code.replace('float gate, unsigned batch){','float gate, unsigned batch, unsigned epoch){')
            code=code.replace('query_idx, state, events, gate, batch);','query_idx, state, events, gate, batch, epoch);')
        if epilogue:
            import re
            code,count=re.subn(r'      maybe_publish\(params.d_topk_dists\[output_offset \+ vec_idx\].*?\);', '', code)
            assert count==1
            at=code.rindex('}')
            code=code[:at]+"""
              // Keep the native scorer's register live ranges out of publishing.
              // Each thread consumes only its own already-written score slots.
              for (size_t i=tid;i<num_vectors_in_cluster;i+=num_threads) {
                float d=params.d_topk_dists[output_offset+i];
                if (d<gate)
                  maybe_publish(d, params.d_topk_pids[output_offset+i], query_idx,
                                state,events,gate,batch
                                #ifdef FAST_RESET
                                ,epoch
                                #endif
                                );
              }
            """+code[at:]
            code=code.replace('__forceinline__ void maybe_publish','__noinline__ void maybe_publish')
            code=code.replace('  unsigned ticket=atomicAdd', '  if (*(volatile unsigned*)(state+1+q)>=512) return;\n  unsigned ticket=atomicAdd')
        self.cta_commit=cta_commit
        if cta_commit:
            if not epilogue:
                raise ValueError('CTA commits require the scan epilogue')
            code=code.replace('float gate, unsigned batch\n#ifdef FAST_RESET',
                              'float gate, unsigned batch, unsigned* committed\n#ifdef FAST_RESET')
            code=code.replace('state,events,gate,batch\n', 'state,events,gate,batch,&has_events\n')
            initial='  const int num_threads = blockDim.x;'
            code=code.replace(initial,initial+'\n  __shared__ unsigned has_events; if (tid==0) has_events=0;')
            anchor='  // Single-producer slot.'
            a,b=code.index(anchor),code.index('  slot.ready_ns=global_ns();')+len('  slot.ready_ns=global_ns();')
            code=code[:a]+"""
              slot.epoch=epoch;
              slot.ready_ns=blockIdx.x;
              atomicExch(committed,1u);
            """+code[b:]
            at=code.rindex('}')
            code=code[:at]+"""
              __syncthreads();
              if (tid==0 && has_events) {
                PageEvent& gate_slot=events[batch*512+blockIdx.x];
                asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&gate_slot.epoch),"r"(epoch) : "memory");
                __threadfence_system();
                gate_slot.ready_ns=global_ns();
              }
            """+code[at:]
        if not release:
            code=code.replace('  PageEvent& slot=', '  return;\n  PageEvent& slot=')
        if no_publish:
            code=code.replace('      maybe_publish(params.', '      if(false) maybe_publish(params.')
        flags=(('-DDELTA_AUDIT',) if audit else ()) + (('-DFAST_RESET',) if fast_reset else ())
        if nvcc:
            digest=hashlib.sha256(code.encode()+str(flags).encode()).hexdigest()[:16]
            dest=OUT/f'short_{digest}.cubin'
            if not dest.exists():
                unit=dest.with_suffix('.cu')
                unit.write_text(code)
                temp=dest.with_suffix(f'.{os.getpid()}.cubin')
                subprocess.run([OUT/'toolchain/bin/nvcc','-std=c++20','-O3','-arch=sm_89',
                                '--expt-relaxed-constexpr','--extended-lambda','--cubin',
                                '-I'+os.environ['CUDA_PATH']+'/include',*flags,unit,'-o',temp],check=True)
                temp.replace(dest)
            self.module=cp.RawModule(path=str(dest))
        else:
            self.module=cp.RawModule(code=code,options=('--std=c++17',)+flags)
        self.fn=self.module.get_function('delta_short')
        self.mark=self.module.get_function('clock_sample')
        self.state=cp.empty(1+batch+2048*batch,'u4')
        ring_len=batch*(512+480) if cta_commit else batch*512
        self.ring_ptr=cp.cuda.runtime.hostAlloc(event_type.itemsize*ring_len,cp.cuda.runtime.hostAllocMapped)
        cd=C.CDLL('libcudart.so.12')
        dev=C.c_void_p()
        cd.cudaHostGetDevicePointer.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_uint]
        assert cd.cudaHostGetDevicePointer(C.byref(dev),self.ring_ptr,0)==0
        self.ring=np.frombuffer((C.c_byte*(event_type.itemsize*ring_len)).from_address(self.ring_ptr),event_type)
        self.ring['epoch'].fill(0)
        self.lib.delta_bind(self.fn.kernel.ptr,self.state.data.ptr,dev,self.gate,batch)
        self.epoch=0
        self.on=False
        self.last=None
        self.clock_storage=cp.empty(1,'u8')
        self.calibrate_clock()
    def calibrate_clock(self):
        # A CUDA launch + sync sandwiches the GPU sample. Use the upper
        # endpoint to report conservative host-visible publication times.
        samples=[]
        for _ in range(32):
            lo=perf_counter_ns()
            self.mark((1,),(1,),(self.clock_storage,))
            cp.cuda.Stream.null.synchronize()
            hi=perf_counter_ns()
            tick=int(self.clock_storage.get()[0])
            samples.append((hi-lo,hi-tick,lo-tick))
        self.clock_width_ns,self.offset_ns,_=min(samples)
    def begin(self,enabled):
        self.on=enabled
        self.lib.delta_enable(enabled)
        if enabled:
            self.epoch+=1
            if self.fast_reset:
                self.lib.delta_epoch(C.c_uint(self.epoch))
                self.previous_hits=self.lib.delta_hit_count()
                return
            self.state.fill(0)
            # Host tracks the current epoch. A scalar store is ordered with
            # all following launches on the native endpoint's default stream.
            self.state[0]=np.uint32(self.epoch)
            self.previous_hits=self.lib.delta_hit_count()
    def end(self):
        if not self.on:
            return np.empty(0,'i4'),np.empty(0,'i8')
        if self.lib.delta_hit_count()!=self.previous_hits+1:
            raise RuntimeError('expected exactly one intercepted original scan kernel')
        slots=np.flatnonzero(self.ring['epoch'][:self.batch*512]==self.epoch)
        self.last=self.ring[slots]
        if self.cta_commit:
            self.group=self.last['ready_ns'].astype('i4')
            stamps=self.ring[self.batch*512+self.group]
            if np.any(stamps['epoch']!=self.epoch):
                raise RuntimeError('uncommitted event group')
            self.last['ready_ns']=stamps['ready_ns']
        self.slots=slots
        return self.last['page'].astype('i4'), self.last['ready_ns'].astype('i8')+self.offset_ns
    def close(self):
        self.lib.delta_enable(0)
        if self.ring_ptr:
            cp.cuda.runtime.freeHost(self.ring_ptr)
            self.ring_ptr=0
