"""Matched CAGRA calls and page publication. Fixture queries in host memory, no free routing."""
import csv,json,sys,os,gc
from pathlib import Path
from time import perf_counter_ns as tick
import numpy as np
import cupy as cp
from cuvs.neighbors import cagra
E=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(E.parent/'E016_batch-flow/code'))
from bench import sq,CFG,FRONTIER,BASE,P,q,active,ranks,physical_index,mem,sync
out=Path(sys.argv[1]);profile='profile' in sys.argv;smoke='smoke' in sys.argv
conf=json.loads((E/'configs/grid.json').read_text())
nrep=1 if smoke or profile else conf['repeats']
b=64;sq.B=b
s=sq.Search(BASE,route_only=True)
params,nbr,dist=s.configure(P)
off=np.load(BASE/'directory.npz')['record_offsets'].astype('i4')
cpu,inv=physical_index(off)
pos=cp.asarray(cpu);del cpu,inv
counts,offset,ids=map(cp.asarray,[s.counts,off,s.ids])
src='\n'.join(f.read_text() for f in [FRONTIER/'spann30_query.cu',E.parent/'E008_gpu-single-copy/code/layout.cu',
    E.parent/'E011_gpu-delivery/code/transport.cu',E.parent/'E013_selective-return/code/select.cu',E/'code/front.cu'])
module=cp.RawModule(code=src,options=('-std=c++17',))
rank_heads,pack,mark,count,scan,emit,mask,enqueue,publish,make_sq,ring=[module.get_function(x) for x in
 'rank_heads pack_meta mark_pages count_words scan_blocks emit_pages mask_rows submit_range publish make_sq ring_doorbell'.split()]
complete,consume=[module.get_function(n) for n in ['complete_sq','consume_cq']]
frozen=cp.empty_like(nbr)
rank=cp.empty_like(nbr);keep=cp.empty(nbr.shape,'u1')
seed=cp.empty((64,10),'u8');meta=cp.empty((2240,4),'i4');qends=cp.empty(64,'i4')
bits=cp.empty(234375,'u4');local=cp.empty(234375,'i4')
sums=cp.empty(917,'i4');size=sums[916:]
limit=conf['max_pages']
# Page IDs and mask have room for any valid page. Reject outsize published lists.
pages=cp.empty(7500000,'i4');slot=cp.empty(7500000,'i4');side=cp.empty(7500000,'u4')
cq=cp.empty((limit,2),'i4');ack=cp.empty(1,'i4')
sqbuf=cp.empty((limit,4),'i4');bell=cp.zeros(4,'i4')
epoch=cp.zeros(1,'i4');i32=np.int32
src16=E.parent/'E016_batch-flow/results/gpu-001/raw'
trace=np.load(src16/'trace.npz')['data']
refpages=np.memmap(src16/'pages.i32','<i4','r')
refs=json.loads((E.parent/'E020_return-path/results/owners-001/raw/summary.json').read_text())['batches']
prior=E.parent/'E020_return-path/results/owners-001/raw'
assert all((r['rep'],r['lo'])==divmod(j*64,1024) for j,r in enumerate(refs))
def mapping(n):
    bits.fill(0)
    mark((n,),(256,),(meta,pos,bits))
    count((916,),(256,),(bits,local,sums))
    scan((1,),(1024,),(sums,))
    emit((916,),(256,),(bits,local,sums,pages,slot))
def suffix(mode):
    h=nbr if mode=='live' else frozen
    s.head_score((5,b),(256,),(s.hvec,s.q,h,i32(P),dist))
    rank_heads((64,),(64,),(h,dist,counts,ids,rank,keep,seed,epoch))
    pack((1,),(256,),(rank,keep,counts,offset,meta,qends))
    mapping(2240)
    if mode=='span':
        side[:limit].fill(0)
        mask((2240,),(256,),(meta,pos,slot,side))
    enqueue((limit//256,),(256,),(pages,size,side,sqbuf,epoch,i32(mode=='span')))
    publish((1,),(1,),(size,bell,epoch))
def query(mode,lo,j):
    if mode=='legacy':
        # E016 splits at the same two stream synchronizations and builds CPU metadata.
        s.route(q[lo:lo+b],P)
        fixed=ranks[j*64:j*64+64];on=active[j*64:j*64+64]
        heads=fixed[on];n=len(heads)
        host=np.empty((n,4),'i4')
        host[:,0]=0;host[:,1]=s.counts[heads]
        host[:,2]=np.broadcast_to(np.arange(64,dtype='i4')[:,None],on.shape)[on]
        host[:,3]=off[heads]
        meta[:n].set(host)
        mapping(n);sync()
        make_sq((limit//256,),(256,),(pages,size,sqbuf,i32(0),sqbuf,i32(42)))
        ring((1,),(1,),(size,i32(0),bell,i32(42)))
    else:
        s.q.set(q[lo:lo+b])
        cagra.search(params,s.index,s.q,P,neighbors=nbr,distances=dist,resources=s.resources)
        graphs[mode].launch(stream=cp.cuda.Stream.null)
    sync()
def check(mode,j,r):
    lo=j%16*64
    raw=nbr.get() if mode=='live' else ranks[j*64:j*64+64]
    d=dist.get()
    order=np.argsort(d,axis=1,kind='stable')
    heads=np.take_along_axis(raw,order,1)
    ds=np.take_along_axis(d,order,1)
    cap=ds[:,:1]*np.float32(1.8)
    on=((ds<=cap)|(cap<=.1)) & (s.counts[heads]>0)
    h=heads[on]
    assert np.array_equal(heads,rank.get()) and np.array_equal(on,keep.get())
    assert np.array_equal(seed.get(),(ds[:,:10].copy().view('u4').astype('u8')<<32)|s.ids[heads[:,:10]])
    assert np.array_equal(meta[:len(h)].get(),np.column_stack((np.zeros_like(h),s.counts[h],np.where(on)[0],off[h])))
    assert np.array_equal(qends.get(),np.cumsum(on.sum(1)))
    ep,n,v,_=bell.get()
    assert n==v and n<=limit and n>0 and ep==epoch.get()[0]
    ack.fill(0)
    complete((limit//256,),(256,),(sqbuf,bell,cq))
    consume((limit//256,),(256,),(cq,bell,ack,ep))
    assert ack.get()[0]==n
    if mode!='live':
        assert np.array_equal(on,active[j*64:j*64+64]) and np.array_equal(heads,raw)
        i=r['i'];start=int(trace[i,20])
        assert n==r['n'] and int(s.counts[h].sum())==r['records']
        ref=refpages[start:start+n]
        assert np.array_equal(ref,pages[:n].get())
        cmds=sqbuf[:n].get()
        assert np.all(cmds[:,2]==1) and np.array_equal(cmds[:,1],np.arange(n)) and np.all(cmds[:,3]==ep)
        if mode=='span':
            m=np.fromfile(prior/f'{i}.mask.u8','u1')
            assert np.array_equal(side[:n].get(),m)
            ranges=np.array([0]+[(((z&-z).bit_length()-1)<<3)+(z.bit_length()-(z&-z).bit_length()+1) for z in range(1,16)])
            assert np.array_equal(cmds[:,0],(ref<<5)|ranges[m])
        else:assert np.array_equal(cmds[:,0],ref)
    saved[mode].append((heads,on,seed.get(),n))
print('CUDA',cp.cuda.runtime.runtimeGetVersion(),'CuPy',cp.__version__,'NumPy',np.__version__,flush=True)
modes=conf['modes']
saved={k:[] for k in modes if k!='legacy'}
graphs={}
frozen.set(ranks[:64]);s.route(q[:64],P)
for mode in saved:
    suffix(mode);sync()
stream=cp.cuda.Stream(non_blocking=True)
for mode in saved:
    with stream:
        stream.begin_capture()
        suffix(mode)
        graphs[mode]=stream.end_capture()
for k in range(5):
    for mode in modes:query(mode,0,0)
rng=np.random.default_rng(conf['seed'])
with (out/'timing.csv').open('x') as f:
    wr=csv.writer(f);wr.writerow('j i rep lo trial mode wall_ms pages'.split())
    for j,r in enumerate(refs[:2] if smoke else refs):
        lo=r['lo'];frozen.set(ranks[j*64:j*64+64]);sync()
        for trial in range(nrep):
            for mode in rng.permutation(modes):
                mode=str(mode)
                if profile:cp.cuda.nvtx.RangePush(f'sw-{j}-{mode}')
                t=tick();query(mode,lo,j);wall=(tick()-t)/1e6
                if profile:cp.cuda.nvtx.RangePop()
                n=bell.get()[2]
                assert 0<n<=limit and (mode=='live' or n==r['n'])
                wr.writerow([j,r['i'],r['rep'],lo,trial,mode,wall,n]);f.flush()
                if trial==0 and mode!='legacy':check(mode,j,r)
        print(j,r['i'],lo,mem(),flush=True)
res={}
for mode,rows in saved.items():
    for k,v in zip(('rank','active','seed','n'),zip(*rows)):res[mode+'_'+k]=np.array(v)
np.savez_compressed(out/'checks.npz',**res,peak_bytes=mem())
print('checked',len(refs[:2] if smoke else refs),'batches','head diff',sum(np.any(a!=z,axis=1).sum() for a,z in zip(res['full_rank'],res['live_rank'])),flush=True)
sync()
graphs.clear();del params,stream,s,module;gc.collect();sync()
