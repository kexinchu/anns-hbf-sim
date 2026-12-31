"""Score the supplementary GPU-selected SPANN visits with the real frozen pages.
Unmetered fixture reads happen once per physical list across all budgets of this
B4. No scoring results or on-clock page service are shared between settings.
"""
from record import E,sha
from trace_spann import BASE,ROOT,Q,GT
import sys,os,time,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cupy as cp
sys.path.insert(0,str(BASE.resolve()))
from spann30_query import Search, TILE
out=Path(sys.argv[1]); t0=time.time()
data=E/'results/spann-supp-001/raw/traces'
traces={}
for f in sorted(data.glob('*.npz')):
    with np.load(f) as z:
        traces[f.stem]={k:z[k] for k in ['selected_heads','active','gt_hits','cuts','fresh_route_us']}
assert len(traces)==12
s=Search(ROOT,resident_fixture=True)
q=np.load(Q)[:1024];gt=np.load(GT)[256:1280]
rng=np.random.default_rng(123871)
# All list data are read directly into pinned host buffers in parallel, off-clock.
pool=ThreadPoolExecutor(max_workers=8)
def read_one(item):
    src,begin,n=item
    assert os.preadv(s.fd,[s.host[begin:begin+n]],src)==n
def fill(h):
    lens=s.offsets[h+1]-s.offsets[h]
    dest=np.cumsum(np.r_[0,lens],dtype='i4'); size=int(dest[-1])*4096
    if s.device is None or s.device.size<size:
        s.host=s.device=None;cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        cap=max(size,1024**3);assert cap<2**31
        s.device=cp.empty(cap,'u1')
        s.host=np.frombuffer(cp.cuda.alloc_pinned_memory(cap),'u1')
    jobs=[(int(s.offsets[x])*4096,int(o)*4096,int(n)*4096) for x,o,n in zip(h,dest,lens)]
    list(pool.map(read_one,jobs))
    s.device[:size].set(s.host[:size]);cp.cuda.Stream.null.synchronize()
    return dest[:-1],size
def from_heads(r,a):
    p=r.shape[1];now=cp.asarray(r)
    dist=cp.empty((4,p),'f4')
    s.head_score(((p+7)//8,4),(256,),(s.hvec,s.q,now,np.int32(p),dist))
    d=dist.get()
    cap=d[:,:1]*1.8
    assert np.array_equal(a,((d<=cap)|(cap<=.1)) & (s.counts[r]>0))
    requested=r[a];lengths=s.counts[requested]
    unique,inverse=np.unique(requested,return_inverse=True)
    return dict(counts=lengths,unique=unique,inverse=inverse,rank=r,owner=np.where(a)[0].astype('i4'),
                ends=np.cumsum((lengths+TILE-1)//TILE,dtype='i4'),per_query=np.cumsum(a.sum(1),dtype='i4'),
                headkeys=(d[:,:10].copy().view('u4').astype('u8')<<32)|s.ids[r[:,:10]])
tot=0
for b in range(256):
    sl=slice(4*b,4*b+4);s.q.set(q[sl])
    plan={k:from_heads(t['selected_heads'][sl],t['active'][sl]) for k,t in traces.items()}
    heads=np.unique(np.concatenate([z['unique'] for z in plan.values()]))
    dest,n=fill(heads);tot+=n
    schedule=list(rng.permutation(list(plan)))
    for k in schedule[-2:]:s.score(plan[k],heads,dest)
    results={}
    for k in schedule:
        t=traces[k];z=plan[k];h=z['unique']
        assert (s.offsets[h+1]-s.offsets[h]).sum()==t['cuts'][b+1]-t['cuts'][b]
        ids,ms=s.score(z,heads,dest)
        hits=(ids[:,:,None]==gt[sl,None,:]).any(1)
        assert (np.diff(np.sort(ids),axis=1)>0).all() and (ids>=0).all() and (ids<30000000).all()
        assert np.array_equal(hits,t['gt_hits'][sl]),(b,k,hits.sum(),t['gt_hits'][sl].sum())
        results[k+'_answer']=ids;results[k+'_score_us']=ms*1000
    np.savez(out/f'b{b:03d}.npz',**results)
    if b%8==0:print(b+1,tot/1e9,time.time()-t0,flush=True)
pool.shutdown()
(out/'info.json').write_text(json.dumps(dict(vram=s.peak,bytes=tot,source={f.stem:sha(f) for f in data.glob('*.npz')}),indent=2))
print('finished',tot,s.peak,time.time()-t0,flush=True)
