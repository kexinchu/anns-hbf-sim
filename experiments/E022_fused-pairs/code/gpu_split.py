"""Isolate segmentation from dedup. No vector loads, no HBF timing."""
from pathlib import Path
from time import perf_counter_ns as tick
import numpy as np
import cupy as cp
import sys,csv,json,hashlib
E=Path(__file__).resolve().parents[1]
def exp(n):return next(E.parent.glob('E%03d_*'%n))
sys.path.insert(0,str(exp(16)/'code'))
from bench import FRONTIER,physical_index,BASE,active,ranks,sync,mem
out=Path(sys.argv[1])
cfg=json.loads((E/'configs/grid.json').read_text())
cap=cfg['slab_pages'];L=cfg['max_lists'];I=np.int32
src='\n'.join(p.read_text() for p in [FRONTIER/'spann30_query.cu',exp(8)/'code/layout.cu',exp(18)/'code/stream.cu',E/'code/fuse.cu',E/'code/split.cu'])
mod=cp.RawModule(code=src,options=('-std=c++17',))
old,split,ends=[mod.get_function(k) for k in ('segment_meta','split_lists','compact_ends')]
off=np.load(BASE/'directory.npz')['record_offsets'].astype('i4');counts=np.diff(off)
cpu,inv=physical_index(off);del inv
for a,z in zip(off[:-1],off[1:]):cpu[a:z].sort()
pos=cp.asarray(cpu);del cpu
pre=exp(16)/'results/gpu-001/raw'
all_pages=np.memmap(pre/'pages.i32','<i4','r')
data=np.load(pre/'trace.npz')['data']
batches=json.loads((exp(20)/'results/owners-001/raw/summary.json').read_text())['batches']
pages=cp.empty(2*cap,'i4');meta=cp.empty((L,4),'i4')
om=cp.empty((2,L,4),'i4');en=cp.empty((2,L),'i4');tot=cp.empty(2,'i4')
cold=cp.empty(64<<20,"u1")
ev=[cp.cuda.Event() for _ in range(3)]
def execute(m,n):
    args=(meta,I(L),pos,pages,I(n),I(cap),om,en,tot)
    sa=(meta,pos,pages,I(L),om);ea=(om,I(L),en,tot)
    sync();t=tick();ev[0].record()
    if m=='parallel':
        split(((L+127)//128,),(128,),sa);ev[1].record()
        ends((2,),(256,),ea)
    else:
        old((2,),(256,),args)
    ev[2].record()
    tiles=tot.get()
    wall=(tick()-t)/1e6
    dev=cp.cuda.get_elapsed_time(ev[0],ev[2])
    first=cp.cuda.get_elapsed_time(ev[0],ev[1]) if m=='parallel' else dev
    return (tiles,dev,first,wall)
rng=np.random.default_rng(cfg['seed']+99)
print('CUDA',cp.cuda.runtime.runtimeGetVersion(),'CuPy',cp.__version__,'NumPy',np.__version__,'bytes',mem(),flush=True)
with (out/'split.csv').open('x') as f:
    w=csv.writer(f);w.writerow('i block trial mode device_ms first_ms wall_ms tiles0 tiles1 meta_sha'.split())
    for ib,b in enumerate(batches):
        i=b['i'];n=b['n'];start=int(data[i,20]);assert cap<n<=cap*2
        ref=all_pages[start:start+n];assert hashlib.sha256(ref).hexdigest()==b['page_sha256']
        pages[:n].set(ref)
        ix=slice(ib*64,ib*64+64);h=ranks[ix][active[ix]]
        x=np.zeros((L,4),'i4');x[:len(h)]=np.column_stack((h+1,counts[h],np.where(active[ix])[0],off[h]))
        meta.set(x)
        for block in range(4):
            ref=None
            for trial in range(-cfg['warmup'],cfg['repeats']):
                for m in rng.permutation(['old','parallel']):
                    if block>=2:cold.fill(37)
                    tiles,dev,first,wall=execute(m,n)
                    if trial<0:
                        arrays=[a.get() for a in [om,en,tot]]
                        assert arrays[0][:,:,1].sum()==b['records']
                        assert np.array_equal(arrays[0][:,:,1].sum(0),x[:,1])
                        dig=hashlib.sha256(b''.join(a.tobytes() for a in arrays)).hexdigest()
                        if ref is None:ref=dig
                        assert ref==dig
                    else:
                        w.writerow([i,block,trial,m,dev,first,wall,*tiles,ref])
            f.flush()
print('verified all 32 original segment plans, peak',mem(),flush=True)
