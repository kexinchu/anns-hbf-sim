"""CUDA control and scoring calibration, isolated arrival order, true FP16 payload."""
import sys,csv,json,gc,os
from pathlib import Path
import numpy as np
import cupy as cp
E=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(E.parent/k/'code') for k in ['E016_batch-flow','E019_continuous-feed']]
from bench import Bench,CFG,FRONTIER,answers,active,ranks,P,mem,sync,truth
from exact import prepare_both
out=Path(sys.argv[1]);ref,orders=[E/'results'/k/'raw' for k in sys.argv[2:4]]
cfg=json.loads((E/'configs/grid.json').read_text())
smoke='smoke' in sys.argv
rows={(b['rep'],b['lo']):b for b in json.loads((ref/'summary.json').read_text())['batches']}
src='\n'.join(p.read_text() for p in (FRONTIER/'spann30_query.cu',E.parent/'E008_gpu-single-copy/code/layout.cu',
    E.parent/'E013_selective-return/code/select.cu',E.parent/'E018_streaming-slots/code/stream.cu',E/'code/stream.cu'))
mod=cp.RawModule(code=src,options=('-std=c++17',))
mask,own,project,poison,consume,finish,release=[mod.get_function(k) for k in
    'mask_rows mark_owners make_mask poison direct finish release_slot'.split()]
hotmod=cp.RawModule(code=src.replace('data+size_t(row)*1024','data+size_t(row&1023)*1024'),options=('-std=c++17',))
hot=hotmod.get_function('direct')
CFG['batch']=[64]
gpu=Bench()
peak=mem()
nmax=CFG['slot_limit']
mbuf=cp.empty(nmax,'u4');owners=cp.empty(nmax*4,'u8')
partial=cp.empty((100000,10),'u8');best=cp.empty((64*35,10),'u8')
store=cp.empty(64*10*max(cfg['shards']),'u8')
events=[cp.cuda.Event() for _ in range(11)]
flag=cp.empty(1,'i4')
rng=np.random.default_rng(cfg['seed'])
cases=[];output=[]
print('CUDA',cp.cuda.runtime.runtimeGetVersion(),'CuPy',cp.__version__,'NumPy',np.__version__,flush=True)
def run(rep,lo,w):
    global peak
    r=rows[rep,lo];i=r['i'];n=r['n']
    old,pages,baseline,_,_=gpu.run(lo,64,rep,0)
    sl=slice(1024*rep+lo,1024*rep+lo+64)
    assert n==old[13] and np.array_equal(baseline,answers[sl])
    a=active[sl];rank=ranks[sl];h=rank[a];nl=len(h)
    who=np.broadcast_to(np.arange(64,dtype='i4')[:,None],a.shape)[a]
    counts=gpu.s.counts[h]
    meta=cp.asarray(np.column_stack((np.zeros(nl,'i4'),counts,who,gpu.off[h])).astype('i4'))
    seed=cp.asarray(np.ascontiguousarray((gpu.dist[:,:10].get().copy().view('u4').astype('u8')<<32)|gpu.s.ids[rank[:,:10]],'u8'))
    ends=cp.asarray(np.cumsum((counts+63)//64,dtype='i4'))
    qends=cp.asarray(np.cumsum(a.sum(1),dtype='i4'))
    m=mbuf[:n];o=owners[:4*n]
    expected=np.fromfile(ref/f'{i}.mask.u8','u1')
    expected_owner=np.fromfile(ref/f'{i}.owners.u64','<u8')
    cq=cp.asarray(np.fromfile(orders/f'{i}.i32','i4'))
    assert len(cq)==n
    args=(meta,gpu.pos,gpu.slot)
    stamp=(np.int32(n),o,m)
    def build():
        events[0].record()
        m.fill(0);events[1].record()
        mask((nl,),(256,),(*args,m));events[2].record()
        o.fill(0);events[3].record()
        own((nl,),(256,),(*args,o));events[4].record()
        project(((n+255)//256,),(256,),stamp);events[5].record()
        events[5].synchronize()
        return [cp.cuda.get_elapsed_time(events[k],events[k+1]) for k in range(5)]
    build()
    assert np.array_equal(m.get(),expected) and np.array_equal(o.get(),expected_owner)
    m.fill(0);mask((nl,),(256,),(*args,m))
    assert np.array_equal(m.get(),expected)
    # Compact the first 1,024 *valid* input rows before poisoning holes.
    # This buffer is only a cache-resident compute proxy, never an answer.
    rows_hot=cp.asarray(np.flatnonzero(expected_owner)[:1024].astype('i4'))
    cache=gpu.landed.reshape(-1,1024)[rows_hot].copy()
    assert cache.nbytes==1<<20 and bool(cp.isfinite(cache.view('f2')).all())
    poison((n,),(256,),(gpu.landed,m))
    tiles=int(ends[-1].get())
    assert tiles<=len(partial)
    gpu.indirect_top((tiles,),(256,),(gpu.landed,gpu.query,meta,ends,np.int32(nl),partial,gpu.pos,gpu.inv,gpu.slot))
    gpu.s.list_top((nl,),(128,),(partial,ends,best))
    gpu.s.batch_top((64,),(128,),(best,qends,seed,gpu.result))
    got=gpu.result.get()
    assert np.array_equal(got,baseline)
    output.append(got);cases.append([i,rep,lo,0,0,r['hits']])
    def evaluate(s):
        buf=store[:64*10*s]
        work=(gpu.landed,cq,gpu.pages,o,gpu.inv,gpu.query,np.int32(n),np.int32(s),buf)
        end=(buf,seed,np.int32(s),gpu.result)
        grid=((4*n+7)//8,)
        gpu.cold.fill(19);sync()
        events[0].record()
        buf.fill(np.uint64(2**64-1));events[1].record()
        consume(grid,(256,),work);events[2].record()
        finish((64,),(128,),end);events[3].record()
        release((1,),(1,),(flag,np.int32(i)));events[4].record()
        buf.fill(np.uint64(2**64-1));events[5].record()
        hot(grid,(256,),(cache,*work[1:]));events[6].record()
        events[6].synchronize()
        got=gpu.result.get()
        assert np.array_equal(got,baseline) and int(flag.get()[0])==i
        assert (got[:,:,None]==truth[lo:lo+64,None,:]).any(-1).sum()==r['hits']
        return got,[cp.cuda.get_elapsed_time(events[k],events[k+1]) for k in (0,1,2,3,5)]
    if len(cases)==1:evaluate(128)
    for j in range(cfg['gpu_repeat']):
        for s in rng.permutation(cfg['shards']):
            s=int(s);gpu.cold.fill(7);sync()
            prep=build()
            got,times=evaluate(s)
            cases.append([i,rep,lo,s,j,r['hits']]);output.append(got)
            w.writerow([i,rep,lo,n,nl,r['records'],r['distinct'],r['pairs'],s,j,*prep,*times])
    peak=max(peak,mem())
with (out/'cost.csv').open('x') as f:
    writer=csv.writer(f)
    writer.writerow('i rep lo pages lists records distinct pairs shards j zero_mask_ms mask_ms zero_owner_ms owners_ms emit_ms reset_ms cold_ms merge_ms fence_ms hot_ms'.split())
    for lo in range(0,64 if smoke else 1024,64):
        prepare_both(gpu,lo,ranks,active)
        for rep in range(1 if smoke else 2):run(rep,lo,writer)
        f.flush()
        print('lo',lo,'cases',len(cases),'peak',peak,flush=True)
np.savez_compressed(out/'answers.npz',cases=cases,answers=np.concatenate(output),peak=peak)
print('verified',64*len(cases),'ordered Top-10',flush=True)
sync();os.close(gpu.fd);del gpu;gc.collect()
cp.get_default_memory_pool().free_all_blocks()
cp.get_default_pinned_memory_pool().free_all_blocks()
