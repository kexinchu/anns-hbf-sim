"""Real CUDA producer and CQ consumer, CPU virtual HBF, no per-batch CPU loopback."""
import ctypes as ct
import argparse, fcntl, json, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import cupy as cp
from record import E,ROOT,sha
sys.path.insert(0,str(E/'gpu'))
from device import Front,G,BELLS,U

def bridge(out,rep,inputs,ref,real=False,stable=False):
    binary=out/'anns_sg3_replay'
    shutil.copy2(ROOT/'build-e039/anns_sg3_replay',binary)
    ranks=E/('gpu/device-001/production.npz' if stable else 'gpu/reference-001/inputs.npz')
    f=Front(cp,ranks,external_slots=True)
    if stable and f.ties is not None:raise ValueError('stable stream must not contain archived rank ties')
    # Reference commands are used only for the final digest comparison.
    mod=cp.RawModule(code=(ROOT/'src/gpu_ftl.hpp').read_text()+'\n'+(E/'code/mailbox.cu').read_text(),
                     options=('-std=c++17',))
    gate,complete=[mod.get_function(name) for name in ('gate','land' if real else 'complete')]
    for k in gate,complete:k.compile()
    pr=cp.cuda.Stream(non_blocking=True);rx=cp.cuda.Stream(non_blocking=True)
    starts=cp.zeros(33,'u4');seen=cp.zeros(2*G,'u4');record=cp.zeros(32,'u4')
    # Header 4 KiB, two page SQs, two doorbell arrays and a bounded CQ.
    words=1024+8*G+4*BELLS+4*20000
    total=words+(20000*1024 if real else 0)
    with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
        path=Path(td)/'queues'
        with path.open('xb') as h:h.truncate(total*4)
        h=np.memmap(path,'u4','r+',shape=(total,))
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
        ring=box[words-80000:words]
        if real:
            from payload import Payload
            flow=Payload(rep,box,starts,sq,f,mod,out)
        def publish(i):
            k,j=divmod(i,2)
            if j==0:f.plan(16*rep+k,frozen=not stable)
            epoch=U(i+1)
            gate((1,),(1,),(box,starts,f.header[j],epoch,f.err))
            f.publish(j,epoch)
        f.sq=list(sq);f.door=list(bells)
        cp.cuda.Device().synchronize()
        with pr:
            pr.begin_capture()
            for i in range(32):
                if real and i>=2:flow.score(i-2)
                publish(i)
            if real:
                flow.score(30)
                flow.score(31)
            graph=pr.end_capture()
        if real:flow.measure()
        endpoint=['--payload',str(path),flow.img['path']] if real else ['--mailbox',str(path)]
        args=[str(binary),*endpoint,str(inputs),str(rep),'2','0',str(out)]
        print('Controller',args,flush=True)
        with open('/tmp/anns-hbf-e031-cpu.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            proc=subprocess.Popen(args)
            try:
                extra=(box[words:],flow.slots) if real else ()
                complete((1,),(32 if real else 1,),(box,sq,ring,starts,seen,record,*extra),stream=rx)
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
                             input_sha256=sha(ranks),frozen=not stable,cuda_graph_launches=1)
                (out/'live.json').write_text(json.dumps(receipt,indent=2))
                print(receipt,flush=True)
                cp.cuda.runtime.hostUnregister(ptr)
        if real and code==0:
            result=flow.check(out)
            result.update(gpu_score_epochs=h[11:13].tolist(),device_pages=h[33:65].tolist())
            assert result['gpu_score_epochs']==[31,32] and result['device_pages']==receipt['completions']
            (out/'payload.json').write_text(json.dumps(result,indent=2))
        assert code==0 and receipt['error']==0 and not receipt['ctrl'][2]
        assert receipt['ctrl'][:2]==[11559448]*2 and receipt['ctrl'][4:]==[31,32,31,32,32,31,32]
        assert np.array_equal(np.diff(receipt['starts']),receipt['completions'])
        assert sha(out/'consumed.bin')==receipt['expected_sq_sha256']
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('rep',type=int,choices=[0,1])
    parser.add_argument('inputs',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('--payload',action='store_true')
    parser.add_argument('--stable',action='store_true')
    args=parser.parse_args()
    if not __debug__:raise RuntimeError('run with checks enabled')
    bridge(args.out,args.rep,args.inputs,args.reference,args.payload,args.stable)
