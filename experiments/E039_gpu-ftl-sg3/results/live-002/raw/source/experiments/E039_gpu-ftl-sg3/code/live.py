"""Real CUDA producer and CQ consumer, CPU virtual HBF, no per-batch CPU loopback."""
import ctypes as ct
import fcntl, json, mmap, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import cupy as cp
from record import E,ROOT,sha
sys.path.insert(0,str(E/'gpu'))
from device import Front,G,BELLS,U

def bridge(out,rep,inputs,ref):
    binary=out/'anns_sg3_replay'
    shutil.copy2(ROOT/'build-e039/anns_sg3_replay',binary)
    f=Front(cp,E/'gpu/reference-001/inputs.npz',external_slots=True)
    mod=cp.RawModule(code=(ROOT/'src/gpu_ftl.hpp').read_text()+'\n'+(E/'code/mailbox.cu').read_text(),
                     options=('-std=c++17',))
    gate,complete=[mod.get_function(name) for name in ('gate','complete')]
    for k in gate,complete:k.compile()
    pr=cp.cuda.Stream(non_blocking=True);rx=cp.cuda.Stream(non_blocking=True)
    starts=cp.zeros(33,'u4');seen=cp.zeros(2*G,'u4');record=cp.zeros(32,'u4')
    # Header 4 KiB, two page SQs, two doorbell arrays and a bounded CQ.
    words=1024+8*G+4*BELLS+4*20000
    with tempfile.TemporaryDirectory(dir=ROOT/'build-e039') as td:
        path=Path(td)/'queues'
        with path.open('xb') as h:h.truncate(words*4)
        h=np.memmap(path,'u4','r+',shape=(words,))
        h[:]=0;h.flush()
        ptr=h.ctypes.data
        cp.cuda.runtime.hostRegister(ptr,h.nbytes,2)
        mapped=ct.c_void_p()
        err=ct.CDLL('libcuda.so.1').cuMemHostGetDevicePointer_v2(ct.byref(mapped),ct.c_void_p(ptr),0)
        assert not err and mapped.value
        mem=cp.cuda.UnownedMemory(mapped.value,h.nbytes,h,device_id=0)
        box=cp.ndarray(h.shape,'u4',memptr=cp.cuda.MemoryPointer(mem,0))
        sq=box[1024:1024+8*G].reshape(2,G,4)
        bells=box[1024+8*G:1024+8*G+4*BELLS].reshape(2,BELLS,2)
        ring=box[-80000:]
        f.sq=list(sq);f.door=list(bells)
        cp.cuda.Device().synchronize()
        with pr:
            pr.begin_capture()
            for k in range(16):
                f.plan(16*rep+k)
                for j in range(2):
                    epoch=U(k*2+j+1)
                    gate((1,),(1,),(box,starts,f.header[j],epoch,f.err))
                    f.publish(j,epoch)
            graph=pr.end_capture()
        args=[str(binary),'--mailbox',str(path),str(inputs),str(rep),'2','0',str(out)]
        print('Controller',args,flush=True)
        with open('/tmp/anns-hbf-e031-cpu.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            proc=subprocess.Popen(args)
            try:
                complete((1,),(1,),(box,sq,ring,starts,seen,record),stream=rx)
                graph.launch(pr)
                code=proc.wait(timeout=600)
                if code:h[2]=h[2] or 99
            except BaseException:
                h[2]=100
                if proc.poll() is None:proc.terminate();proc.wait()
                raise
            finally:
                rx.synchronize();pr.synchronize()
                receipt=dict(ctrl=h[:11].tolist(),error=int(f.err.get()[0]),starts=starts.get().tolist(),
                             completions=record.get().tolist(),controller=proc.returncode,rep=rep,
                             fees_sha256=sha(inputs/'fees.csv'),expected_sq_sha256=sha(ref/f'commands{rep}.bin'),
                             input_sha256=sha(E/'gpu/reference-001/inputs.npz'),cuda_graph_launches=1)
                (out/'live.json').write_text(json.dumps(receipt,indent=2))
                print(receipt,flush=True)
                cp.cuda.runtime.hostUnregister(ptr)
        assert code==0 and receipt['error']==0 and not receipt['ctrl'][2]
        assert receipt['ctrl'][:2]==[11559448]*2 and receipt['ctrl'][4:]==[31,32,31,32,32,31,32]
        assert np.array_equal(np.diff(receipt['starts']),receipt['completions'])
        assert sha(out/'consumed.bin')==receipt['expected_sq_sha256']
if __name__=='__main__':bridge(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))
