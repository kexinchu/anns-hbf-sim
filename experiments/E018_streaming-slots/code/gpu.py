"""Real one-copy distance/merge verification; the full archived payload is a fixture."""
from pathlib import Path
from time import perf_counter_ns as tick
import csv,gc,os,sys,json
import numpy as np
import cupy as cp
E=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(E.parent/'E016_batch-flow/code'))
from bench import Bench,CFG,FRONTIER,answers,active,ranks,P,mem,sync,truth
out=Path(sys.argv[1])
smoke='smoke' in sys.argv
cfg=json.loads((E/'configs/grid.json').read_text())
sizes=sorted(set(cfg['geometric']+cfg['boundary']))
CFG['batch']=sorted(set(sizes+[16,12,24]))
rng=np.random.default_rng(cfg['seed'])
gpu=Bench()
src=(FRONTIER/'spann30_query.cu').read_text()+'\n'+(E.parent/'E008_gpu-single-copy/code/layout.cu').read_text()
src+='\n'+(E/'code/stream.cu').read_text()
old='packed + layout_byte_offset(p, slot)'
assert src.count(old)==2
# Only indirect_top is instantiated for the two sliced payload kernels.
expr='(layout_byte_offset(p, slot) - size_t(m.x)*4096)'
mod=cp.RawModule(code=src.replace(old,'packed + '+expr),options=('-std=c++17',))
hotmod=cp.RawModule(code=src.replace(old,'packed + ('+expr+' & ((1ull<<20)-1))'),options=('-std=c++17',))
partition=mod.get_function('segment_meta')
tile=mod.get_function('indirect_top')
hot=hotmod.get_function('indirect_top')
reduce_list=mod.get_function('list_top')
merge=mod.get_function('update_top')
release=mod.get_function('release_slot')
# Deployment stores the posting-to-position array in this order instead of
# the original order. The fixture needs both to populate the archived pages.
sorted_cpu=gpu.pp.copy()
for a,z in zip(gpu.off,gpu.off[1:]):sorted_cpu[a:z].sort()
sorted_pos=cp.asarray(sorted_cpu)
del sorted_cpu
maxs=32
maxlists=64*P
em=cp.empty((maxs,maxlists,4),'i4')
en=cp.empty((maxs,maxlists),'i4')
totals=cp.empty(maxs,'i4')
tmp=cp.empty((100000,10),'u8')
lists=cp.empty((maxlists,10),'u8')
state=cp.empty((2,64,10),'u8')
flag=cp.zeros(1,'i4')
times=[cp.cuda.Event() for _ in range(1+maxs*5)]
prep_events=[cp.cuda.Event(),cp.cuda.Event()]
print('CUDA',cp.cuda.runtime.runtimeGetVersion(),'cupy',cp.__version__,'preallocated',mem(),flush=True)
def run(lo,b,rep,target):
    row,pages,ref,_,_=gpu.run(lo,b,rep,0)
    sl=slice(rep*1024+lo,rep*1024+lo+b)
    rank=ranks[sl]
    mask=active[sl]
    h=rank[mask]
    owner=np.broadcast_to(np.arange(b,dtype='i4')[:,None],mask.shape)[mask]
    ends=cp.asarray(np.cumsum(mask.sum(1),dtype='i4'))
    top=(gpu.dist[:b,:10].get().copy().view('u4').astype('u8')<<32)|gpu.s.ids[rank[:,:10]]
    seed=cp.asarray(np.ascontiguousarray(top,dtype='u8'))
    m=cp.asarray(np.column_stack((np.zeros(len(h),'i4'),gpu.s.counts[h],owner,gpu.off[h])).astype('i4'))
    n=len(pages)
    nl=len(h)
    assert n==row[13] and np.array_equal(ref,answers[sl])
    def evaluate(mib,warm=False):
        cap=mib*256
        ns=(n+cap-1)//cap
        assert 0<ns<=maxs
        meta=em.ravel()[:ns*nl*4].reshape(ns,nl,4)
        seg=en.ravel()[:ns*nl].reshape(ns,nl)
        # One compact tile count copied per slab, with its transfer and host
        # fence in the wall time. Other buffers are allocated before timing.
        args=(m,np.int32(nl),sorted_pos,gpu.pages,np.int32(n),np.int32(cap),meta,seg,totals)
        actual=totals[:ns]
        sync()
        t=tick()
        prep_events[0].record()
        partition((ns,),(256,),args)
        prep_events[1].record()
        tiles=actual.get()
        prep=(tick()-t)/1e6
        prep_dev=cp.cuda.get_elapsed_time(*prep_events)
        assert tiles.min()>0 and tiles.max()<=len(tmp)
        tasks=[]
        for s in range(ns):
            start=4096*s*cap
            # Address in the kernel is relative to this slab, never the full buffer.
            startptr=gpu.landed[start:min(n*4096,start+cap*4096)]
            args=(gpu.query,meta[s],seg[s],np.int32(nl),tmp,sorted_pos,gpu.inv,gpu.slot)
            tasks.append(((int(tiles[s]),),(startptr,*args),(gpu.landed,*args),
                         (tmp,seg[s],lists),(lists,ends,seed if not s else state[(s-1)%2],state[s%2]),(flag,np.int32(s+1))))
        gpu.cold.fill(19)
        sync()
        times[0].record()
        for j,(grid,cold_args,hot_args,largs,merge_args,relargs) in enumerate(tasks):
            tile(grid,(256,),cold_args);times[4*j+1].record()
            reduce_list((nl,),(128,),largs);times[4*j+2].record()
            merge((b,),(128,),merge_args);times[4*j+3].record()
            release((1,),(1,),relargs);times[4*j+4].record()
        for j,(grid,_,hot_args,*_) in enumerate(tasks):
            hot(grid,(256,),hot_args);times[4*ns+j+1].record()
        times[5*ns].synchronize()
        answer=state[(ns-1)%2,:b].get().astype('i4')
        assert flag.get()[0]==ns and np.array_equal(answer,ref),(lo,b,rep,mib,np.where(answer!=ref))
        events=np.array([cp.cuda.get_elapsed_time(times[i],times[i+1]) for i in range(5*ns)])
        assert np.isfinite(events).all() and (events>=0).all()
        counts=meta[:,:,1].get()
        assert np.array_equal(counts.sum(0),gpu.s.counts[h])
        assert np.array_equal(((counts+63)//64).sum(1),tiles)
        if not warm:
            hit=(answer[:,:,None]==truth[lo:lo+b,None,:]).any(-1).sum()
            records=counts.sum(1)
            for s in range(ns):
                d,l,k,f=events[s*4:s*4+4]
                writer.writerow([rep,lo,target,b,mib,s,ns,n,min(cap,n-s*cap),nl,records[s],tiles[s],prep,prep_dev,d,l,k,f,events[4*ns+s],hit])
            answers_out.append(answer);cases.append([rep,lo,target,b,mib,ns,int(hit)])
    if not cases:evaluate(512,True)
    for sz in rng.permutation([4096,*cfg['chunks_mib']]):evaluate(int(sz))
    return mem()

cases=[];answers_out=[]
log=(out/'cost.csv').open('x',newline='')
writer=csv.writer(log)
writer.writerow('rep lo nominal b mib j chunks pages chunk_pages lists records tiles prep_ms prep_device_ms score_ms list_ms merge_ms release_ms hot_ms hits'.split())
carry=[{},{}]
peak=0
for base in range(0,64 if smoke else 1024,64):
    for rep in range(1 if smoke else 2):
        gpu.prepare(base,rep)
        gpu.images.update(carry[rep])
        carry[rep]={k:v for k,v in gpu.images.items() if k>=base}
        for target in rng.permutation(sizes):
            target=int(target)
            for lo in range(0,1024,target):
                end=min(1024,lo+target)
                if not base<end<=base+64:continue
                if target not in (48,64) and not (lo==0 or lo<=512<end or lo<=896<end):continue
                peak=max(peak,run(lo,end-lo,rep,target))
    log.flush()
    print('group',base//64+1,'cases',len(cases),'peak',peak,flush=True)
log.close()
np.savez_compressed(out/'answers.npz',cases=cases,answers=np.concatenate(answers_out),peak=peak)
print('verified',len(cases),'groups',sum(x[3] for x in cases),'ordered answers',flush=True)
os.close(gpu.fd)
del gpu
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
cp.get_default_pinned_memory_pool().free_all_blocks()
