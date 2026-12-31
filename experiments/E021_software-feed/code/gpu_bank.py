"""GPU-resident SQ permutation after submit_range and before the existing doorbell.
Time complete software reorder, including scratch reset, launches and completion.
The actual GPU slot permutation from the median measurement drives the HBF replay.
"""
from pathlib import Path
import csv
import json
import sys
from time import perf_counter_ns as tick
import numpy as np
import cupy as cp

E=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1])
cfg=json.loads((E/'configs/grid.json').read_text())
G=524288
B=20000
R=64
limit=2*G
assert (cfg['max_pages'],cfg['banks'],cfg['qd'],cfg['repeats'])==(limit,B,B,7)
old=E.parent/'E016_batch-flow/results/gpu-001/raw'
prior=E.parent/'E020_return-path/results/owners-001/raw'
trace=np.load(old/'trace.npz')['data']
pages=np.memmap(old/'pages.i32','<i4','r')
batches=json.loads((prior/'summary.json').read_text())['batches']
assert len(batches)==32
module=cp.RawModule(code=(E/'code/bank.cu').read_text(),options=('-std=c++17',))
kernels=[module.get_function(k) for k in
         ['clear_counts','place_slots','count_tiles','scan_tiles','pack_sq']]
# Existing front end owns the page table, published size and one input SQ.
p=cp.empty(limit,'i4')
n=cp.empty(1,'i4')
src=cp.empty((limit,4),'i4')
# One shared workspace. The original SQ and output SQ exchange roles at
# publication, so a single spare SQ suffices under serialized GPU launches.
counts=cp.empty(2*B+1,'i4')
slots=cp.empty(2*R*B,'i4')
tiles=cp.empty(2*R*40,'i4')
dst=cp.empty_like(src)
workspace=sum(x.nbytes for x in (counts,slots,tiles,dst))
assert workspace==27197700
stamps=[cp.cuda.Event() for _ in range(6)]
sync=cp.cuda.Stream.null.synchronize
calls=list(zip(kernels,[157,4096,5120,2,5120],[256,256,512,512,512],
               [(counts,),(p,n,counts,slots),(counts,tiles),(tiles,),(src,n,counts,slots,tiles,dst)]))
def run():
    t=tick()
    stamps[0].record()
    for j,(kernel,blocks,threads,args) in enumerate(calls):
        kernel((blocks,),(threads,),args)
        stamps[j+1].record()
    sync()
    wall=(tick()-t)*1e-6
    times=[cp.cuda.get_elapsed_time(a,b) for a,b in zip(stamps,stamps[1:])]
    return [wall,*times,sum(times)]

def fixture(page, address, epoch):
    # Validation-only inputs reproduce both 16-byte front-end descriptor formats.
    m=len(page)
    cmd=np.empty((m,4),'i4')
    cmd[:,0]=address
    cmd[:,1]=np.arange(m,dtype='i4')
    cmd[:,2]=1
    cmd[:,3]=epoch
    n.set(np.array([m],'i4'))
    p[:m].set(page)
    src[:m].set(cmd)
    sync()
    return cmd

def validate(page, cmd, packed, overflow):
    order=packed[:,1].copy()
    assert np.all((0<=order)&(order<len(page)))
    assert np.array_equal(packed,cmd[order])
    assert np.all(np.bincount(order,minlength=len(page))==1)
    hist=[np.bincount(part%B,minlength=B) for part in np.array_split(page,[G])]
    assert overflow==int(max(int(h.max()) for h in hist)>R)
    if overflow:
        assert np.array_equal(order,np.arange(len(page)))
    else:
        for g,h in enumerate(hist):
            ix=order[g*G:(g+1)*G]
            assert np.all(ix//G==g)
            # The bank stream is deterministic. Within a bank, atomic issue
            # order can differ, hence use the actual slot IDs for replay.
            expected=np.nonzero(np.arange(R)[:,None]<h[None,:])[1]
            assert np.array_equal(page[ix]%B,expected)
    return order

print('CUDA',cp.cuda.runtime.runtimeGetVersion(),'CuPy',cp.__version__,
      'workspace_bytes',workspace,flush=True)
for m in (64,65):
    page=np.arange(m,dtype='i4')*B
    cmd=fixture(page,page,1)
    run()
    validate(page,cmd,dst[:m].get(),int(counts[-1:].get()[0]))
print('round-64 boundary and overflow identity checked',flush=True)
code=np.array([0]+[(((z&-z).bit_length()-1)<<3)+z.bit_length()-(z&-z).bit_length()+1
                   for z in range(1,16)],'i4')
header='i rep lo n j warmup chosen overflow wall_ms zero_ms place_ms count_ms scan_ms pack_ms kernel_ms workspace_bytes'
with (out/'cost.csv').open('x',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(header.split())
    for idx,b in enumerate(batches):
        i=b['i']
        m=b['n']
        start=int(trace[i,20])
        assert (b['rep'],b['lo'],64,0)==tuple(trace[i,:4])
        assert G<m<=limit and m==trace[i,13]
        page=np.asarray(pages[start:start+m])
        mask=np.fromfile(prior/f'{i}.mask.u8','u1')
        assert len(mask)==m and np.all((mask>0)&(mask<=15))
        cmd=fixture(page,(page<<5)|code[mask],idx+1)
        samples=[]
        captures=[]
        for j in range(10):
            timings=run()
            overflow=int(counts[-1:].get()[0])
            # Copy after stopping both clocks, only to save the chosen run.
            samples.append((timings,overflow))
            captures.append(dst[:m].get() if j>=3 else None)
        chosen=sorted(range(3,10),key=lambda j:samples[j][0][0])[3]
        timings,overflow=samples[chosen]
        assert all(x[1]==overflow for x in samples)
        order=validate(page,cmd,captures[chosen],overflow)
        # Full return has a different address field but the same permutation
        # because bank ownership is read independently from the page table.
        assert np.array_equal(captures[chosen][:,0]>>5,page[order])
        with (out/f'{i}.i32').open('xb') as dstfile:
            order.astype('<i4',copy=False).tofile(dstfile)
        for j,(cost,flag) in enumerate(samples):
            writer.writerow([i,b['rep'],b['lo'],m,j,int(j<3),int(j==chosen),flag,*cost,workspace])
        f.flush()
        print(i,m,chosen,overflow,'wall_ms',timings[0],'event_ms',timings[-1],flush=True)
        del captures
sync()
print('verified 32 median permutations, 320 samples including 96 warmups',flush=True)
