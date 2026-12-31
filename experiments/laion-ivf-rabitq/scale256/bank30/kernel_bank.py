"""Widen the scored cold-page pool in the real short scan; poll causal wave doorbells."""
import ctypes as C
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
import cupy as cp
import numpy as np
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC.parent/'delta30'))
from kernel import NativeDelta,event_type
from kernel_build import OUT as PREVIOUS

OUT=Path('build/bank30/kernel').absolute()
OUT.mkdir(parents=True,exist_ok=True)
event_out=np.dtype([('page','u4'),('group','u4'),('ready','u8')])
stage_out=np.dtype([('ready','u8'),('done','u8'),('cap','u4'),('pool','u4'),('group','u4'),('pad','u4')])
def compile_binaries():
    ep=(PREVIOUS/'short_2dda02d310754784.cu').read_text()
    assert 'slot.pid=pid;' in ep and '  const int block_id = blockIdx.x;' in ep
    # Prefix ID is metadata for a ticket. It never enters the address calculation.
    ep=ep.replace('slot.pid=pid;','slot.pid=pid | ((blockIdx.x/480u)<<30);')
    at=ep.index('extern "C" __global__ void delta_short')
    ep=ep[:at]+(SRC/'kernel_pool.cuh').read_text()+'\n'+ep[at:]
    at=ep.rindex('}')
    ep=ep[:at]+' bank_pool_epilogue(params,output_offset,num_vectors_in_cluster,query_idx,batch,epoch,state,events);\n'+ep[at:]
    key=hashlib.sha256(ep.encode()).hexdigest()[:16]
    cubin=OUT/f'pool_{key}.cubin'
    if not cubin.exists():
        unit=cubin.with_suffix('.cu');unit.write_text(ep)
        subprocess.run([PREVIOUS/'toolchain/bin/nvcc','-std=c++20','-O3','-arch=sm_89','--cubin','--expt-relaxed-constexpr','--extended-lambda','-DFAST_RESET','-DDELTA_AUDIT','-I'+os.environ['CUDA_PATH']+'/include',unit,'-o',cubin],check=True)
    src=SRC/'kernel_select.cpp'; host=OUT/('selector_'+hashlib.sha256(src.read_bytes()).hexdigest()[:16]+'.so')
    if not host.exists():
        subprocess.run(['g++','-std=c++20','-O3','-march=native','-fPIC','-pthread','-shared',src,'-o',host],check=True)
    return cubin,host

class NativeBank:
    def __init__(self, small=False):
        self.original=NativeDelta(4,nvcc=True,fast_reset=True,epilogue=True,audit=False,small=small)
        self.library=self.original.library;self.lib=self.original.lib
        self.cubin,host=compile_binaries()
        self.module=cp.RawModule(path=str(self.cubin))
        self.fn=self.module.get_function('delta_short')
        self.epoch=0
        self.state=cp.empty(1+4+2048*4+4,'u4')
        self.ring_ptr=cp.cuda.runtime.hostAlloc(9732*event_type.itemsize,cp.cuda.runtime.hostAllocMapped)
        self.dev=C.c_void_p()
        cd=C.CDLL('libcudart.so.12')
        cd.cudaHostGetDevicePointer.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_uint]
        assert not cd.cudaHostGetDevicePointer(C.byref(self.dev),self.ring_ptr,0)
        self.old_dev=C.c_void_p()
        assert not cd.cudaHostGetDevicePointer(C.byref(self.old_dev),self.original.ring_ptr,0)
        self.ring=np.frombuffer((C.c_byte*(9732*event_type.itemsize)).from_address(self.ring_ptr),event_type)
        self.ring['epoch'].fill(0)
        self.cpu=C.CDLL(str(host))
        self.cpu.bank_worker.argtypes=[C.c_void_p,C.c_int];self.cpu.bank_worker.restype=C.c_void_p
        self.cpu.bank_start.argtypes=[C.c_void_p,C.c_int]; self.cpu.bank_finish.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_void_p]
        self.cpu.bank_destroy.argtypes=[C.c_void_p]
        self.workers={policy:self.cpu.bank_worker(self.ring_ptr,policy=='bank') for policy in ('score','bank')}
        self.records={m:np.empty(2048,event_out) for m in self.workers}
        self.stages={m:np.empty(4,stage_out) for m in self.workers}
    def begin(self,mode):
        self.mode=mode
        if mode=='legacy':
            self.lib.delta_bind(self.original.fn.kernel.ptr,self.original.state.data.ptr,self.old_dev,self.original.gate,4)
            self.original.begin(True)
            return
        self.epoch+=1
        self.lib.delta_bind(self.fn.kernel.ptr,self.state.data.ptr,self.dev,self.original.gate,4)
        self.lib.delta_epoch(C.c_uint(self.epoch));self.lib.delta_enable(1)
        cp.cuda.runtime.memsetAsync(self.state.data.ptr+4*(1+4+2048*4),0,16,0)
        modes=self.workers if mode=='trace' else (() if mode=='producer' else (mode,))
        for m in modes:self.cpu.bank_start(self.workers[m],self.epoch)
    def end(self):
        if self.mode=='legacy':return self.original.end()
        modes=self.workers if self.mode=='trace' else (() if self.mode=='producer' else (self.mode,))
        output={}
        for m in modes:
            n=self.cpu.bank_finish(self.workers[m],self.epoch,self.records[m].ctypes.data,self.stages[m].ctypes.data)
            output[m]=self.records[m][:n].copy()
        ctl=self.ring[:2048]
        self.credit=ctl[ctl['epoch']==self.epoch].copy()
        self.credit_slots=np.flatnonzero(ctl['epoch']==self.epoch)
        assert all(len(self.credit)==len(o)==len(np.unique(o['page'])) for o in output.values())
        self.waves=self.ring[9728:9732].copy()
        assert (self.waves['epoch']==self.epoch).all()
        return output
    def close(self):
        for w in self.workers.values():self.cpu.bank_destroy(w)
        cp.cuda.runtime.freeHost(self.ring_ptr)
        self.original.close()
