"""Real GPU paired experiments on the two E021 slabs. All image setup is outside timing."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns as tick
import csv,json,os,sys,gc
import numpy as np
import cupy as cp
E=Path(__file__).resolve().parents[1]
def exp(n):return next(E.parent.glob('E%03d_*'%n))
sys.path.insert(0,str(exp(16)/'code'))
from bench import Bench,CFG,FRONTIER,answers,active,ranks,mem,sync,truth
out=Path(sys.argv[1]);smoke='smoke' in sys.argv
cfg=json.loads((E/'configs/grid.json').read_text())
rng=np.random.default_rng(cfg['seed']+(1 if 'second' in sys.argv else 0))
with_head='head' in sys.argv
cfgm=cfg['variants']+(['head'] if with_head else [])
paths=cfg['paths']
CFG['batch']=[64]
g=Bench()
src='\n'.join(p.read_text() for p in [FRONTIER/'spann30_query.cu',exp(8)/'code/layout.cu',
    exp(13)/'code/select.cu',exp(18)/'code/stream.cu',exp(21)/'code/front.cu',E/'code/fuse.cu'])
if with_head:
    assert src.count('make_int4(0,counts[h],i/35,off[h])')==1
    src=src.replace('make_int4(0,counts[h],i/35,off[h])','make_int4(h+1,counts[h],i/35,off[h])')
    src+='\n'+(E/'code/head.cu').read_text()
old='packed + layout_byte_offset(p, slot)'
assert src.count(old)==2
expr='(layout_byte_offset(p, slot) - size_t(m.x)*4096)'
def module(offset):
    return cp.RawModule(code=src.replace(old,'packed + '+offset),options=('-std=c++17',))
mod=module(expr);hotmod=module('('+expr+' & ((1ull<<20)-1))')
hot=hotmod.get_function('indirect_top')
(tile,partition,reduced,merge,release,mask,compact,ends,submit,submit_own,publish)=[mod.get_function(k) for k in
 'indirect_top segment_meta list_top update_top release_slot mask_rows compact_pairs compact_ends submit_range submit_owners publish'.split()]
cap=cfg['slab_pages'];lim=2*cap;L=cfg['max_lists'];I=np.int32
assert lim==len(g.pages) and g.s.counts.max()<=cfg['list_capacity']==4096 and cap==524288 and L==2240
# Use one sorted posting index in service. An unsorted copy exists only to
# populate real database pages from the immutable benchmark fixture.
cpu=g.pp.copy()
for a,z in zip(g.off,g.off[1:]):cpu[a:z].sort()
pos=cp.asarray(cpu)
if with_head:
    from previous import build as build_previous
    t=tick();index_host=build_previous(cpu,g.off)
    assert sha256(index_host).hexdigest()=='0873c42e50c35c0e4bbee15785e387ab59e6cb8b8d26b40f8e072af427844ec7'
    print('static index generation+hash ms',(tick()-t)/1e6,'bytes',index_host.nbytes,flush=True)
    index=cp.asarray(index_host);del index_host
    heads=cp.empty(len(g.off),'u8')
    packmeta=mod.get_function('pack_meta')
    dbcounts=cp.asarray(g.s.counts);dboff=cp.asarray(g.off)
    headpages=mod.get_function('head_pages');headpairs=mod.get_function('head_pairs')
del cpu
meta=cp.zeros((L,4),'i4');om=cp.empty((2,L,4),'i4');en=cp.empty((2,L),'i4')
counts=cp.empty(2,'i4');owner=cp.empty(lim*4,'u8');packed=cp.empty(L*4096,'i4')
side=cp.empty(lim,'u4');epoch=cp.ones(1,'i4')
tmp=cp.empty((80000,10),'u8');cands=cp.empty((L,10),'u8');state=cp.empty((2,64,10),'u8')
flag=cp.zeros(1,'i4');bits=g.bits[0];sums=g.sums[0];size=sums[916:];bell=g.bell[0]
warm_data=cp.empty(1<<20,'u1')
events=[cp.cuda.Event() for _ in range(11)]
pairtruth={(int(r['i']),int(r['j'])):r for r in csv.DictReader(open(E/'analysis/pairs.csv'))}
prior=exp(20)/'results/owners-001/raw'
batches=json.loads((prior/'summary.json').read_text())['batches']
real_pages=np.memmap(exp(16)/'results/gpu-001/raw/pages.i32','<i4','r')
d=np.load(exp(16)/'results/gpu-001/raw/trace.npz')['data']
stream=cp.cuda.Stream(non_blocking=True)
graphs={}
def build(mode,path):
    bits.fill(0)
    if mode=='head':
        heads.fill(0)
        headpages((L,),(256,),(meta,index,bits,heads))
    else:g.mark_pages((L,),(256,),(meta,pos,bits))
    g.count_words((916,),(256,),(bits,g.local,sums))
    g.scan_blocks((1,),(1024,),(sums,))
    g.emit_pages((916,),(256,),(bits,g.local,sums,g.pages,g.slot))
    span=I(path=='span')
    if mode=='head':
        if span:side.fill(0)
        headpairs((L,),(256,),(meta,index,g.slot,heads,packed,om,side,span,I(L)))
        submit((lim//256,),(256,),(g.pages,size,side,g.sq,epoch,span))
    elif mode=='base':
        if span:
            side.fill(0)
            mask((L,),(256,),(meta,pos,g.slot,side))
        submit((lim//256,),(256,),(g.pages,size,side,g.sq,epoch,span))
    else:
        owner.fill(0)
        compact((L,),(256,),(meta,pos,g.slot,owner,packed,om,I(mode=='retain'),I(L)))
        submit_own((lim//256,),(256,),(g.pages,size,owner,g.sq,epoch,span))
    publish((1,),(1,),(size,bell,epoch))
for m in cfgm:
    for path in paths:
        build(m,path);sync()
        with stream:
            stream.begin_capture();build(m,path);graphs[m,path]=stream.end_capture()
def ev(a,b):
    return float(cp.cuda.get_elapsed_time(events[a],events[b]))
def digest(x):
    return sha256(x.tobytes()).hexdigest()
def writer(file,names):
    f=(out/file).open('x',newline='')
    w=csv.writer(f);w.writerow(names.split());return w,f
wf,ff=writer('front.csv','i trial mode path order graph_ms wall_ms')
ws,fs=writer('score.csv','i trial mode path j order records tiles prep_ms prep_wall_ms cold_ms hot_ms list_ms merge_ms release_ms')
wc,fc=writer('checks.csv','i mode path j pages scored tiles owners_sha pairs_sha cmd_sha answer_sha hits')
cases=[];result=[];peak=mem()
print('CUDA',cp.cuda.runtime.runtimeGetVersion(),'CuPy',cp.__version__,'NumPy',np.__version__,'setup',peak,flush=True)
def verify(mode,path,i,pages,ans,lens,tiles,hits):
    n=len(pages)
    assert np.array_equal(g.pages[:n].get(),pages)
    assert np.array_equal(bell.get(),[1,n,n,0])
    cmd=g.sq[:n].get()
    assert (cmd[:,2:]==1).all() and np.array_equal(cmd[:,1],np.arange(n))
    lane=np.fromfile(prior/f'{i}.mask.u8','u1')
    code=np.array([0]+[(((z&-z).bit_length()-1)<<3)+(z.bit_length()-(z&-z).bit_length()+1) for z in range(1,16)])
    assert np.array_equal(cmd[:,0],pages if path=='full' else (pages<<5)|code[lane])
    for j in range(2):
        ref=pairtruth[i,j];s=j*cap;z=min(n,s+cap);p=om[j].get()
        assert np.array_equal(en[j].get(),np.cumsum((p[:,1]+63)//64))
        assert (p[:,1]>=0).all() and (p[:,1]<=4096).all()
        assert p[:,1].sum()==int(ref['pairs' if mode in ('fused','head') else 'records'])==lens[j]
        oh=ph='-'
        if mode!='base':
            if mode!='head':
                own=owner[4*s:4*z].get()
            else:
                active_heads=np.zeros(len(g.off),dtype='u8')
                orig=meta.get()
                for h,k,q,_ in orig:
                    if k:active_heads[h]|=np.uint64(1<<int(q))
                assert np.array_equal(active_heads,heads.get()) and not active_heads[0]
            vals=packed.get()
            # Verify the consumed stream, independent of atomic winner order.
            v=np.concatenate([vals[a:a+k].astype('u8')|(int(q)<<32) for _,k,q,a in p if k])
            v.sort()
            if mode=='retain':v=np.unique(v)
            if mode=='head':
                # Reconstruct ownership from the actual scored rows. This check
                # is outside the timed region and uses no deployed owner table.
                pp=(v&0xffffffff).astype('i4')
                slot=np.searchsorted(pages[s:z],pp>>2)
                assert np.array_equal(pages[s:z][slot],pp>>2)
                own=np.zeros(4*(z-s),'u8')
                np.bitwise_or.at(own,slot*4+(pp&3),np.uint64(1)<<(v>>32))
            oh=digest(own)
            assert oh==ref['owners_sha'],(i,j,oh)
            ph=digest(v)
            assert ph==ref['pairs_sha'] and len(v)==int(ref['pairs']),(i,j,ph)
        wc.writerow([i,mode,path,j,z-s,lens[j],tiles[j],oh,ph,digest(cmd[s:z]),digest(ans),hits])
def run(r):
    global peak
    i,lo,rep,n=[r[k] for k in ['i','lo','rep','n']]
    g.prepare(lo,rep)
    row,pages,ref,*_=g.run(lo,64,rep,0)
    assert cap<n<=lim and np.array_equal(real_pages[int(d[i,20]):int(d[i,20])+n],pages)
    ix=slice(rep*1024+lo,rep*1024+lo+64)
    h=ranks[ix][active[ix]]
    nl=len(h);qs=np.where(active[ix])[0]
    assert nl<=L and np.array_equal(ref,answers[ix])
    host=np.zeros((L,4),'i4')
    host[:nl,0]=h+1  # m.x otherwise unused in page generation
    host[:nl,1]=g.s.counts[h];host[:nl,2]=qs;host[:nl,3]=g.off[h]
    meta.set(host)
    qe=cp.asarray(np.cumsum(active[ix].sum(1),dtype='i4'))
    if with_head:
        # Same GPU-generated metadata consumed by all front graphs. The E021
        # route already charges pack_meta. One int4 store now includes the ID.
        packmeta((1,),(256,),(cp.asarray(ranks[ix]),cp.asarray(active[ix],dtype='u1'),dbcounts,dboff,meta,qe))
        assert np.array_equal(meta.get(),host) and np.array_equal(qe.get(),np.cumsum(active[ix].sum(1)))
    seed=cp.asarray((g.dist[:64,:10].get().copy().view('u4').astype('u8')<<32)|g.s.ids[ranks[ix][:,:10]])
    # Fill the 1 MiB hot proxy only with valid finite rows of this batch.
    maskcpu=np.fromfile(prior/f'{i}.mask.u8','u1')[:4096]
    rows=np.flatnonzero((maskcpu[:,None]&(1<<np.arange(4)))!=0)[:1024]
    warm_data[:]=g.landed.reshape(-1,1024)[cp.asarray(rows)].ravel()
    assert cp.isfinite(warm_data.view('f2')).all().item()
    ptr=[g.landed[:cap*4096],g.landed[cap*4096:]]
    checks={}
    # A second randomized, re-warmed base/head block reuses the resident
    # payload only. Its samples are separately numbered and never pooled.
    reps=1 if smoke else cfg['repeats']
    trials=[(t,t,cfgm) for t in range(-cfg['warmup'],reps)]
    if with_head and not smoke:
        trials+=[(t,t+reps,['base','head']) for t in range(-cfg['warmup'],reps)]
    for trial,sample,choices in trials:
        # Two graphs per variant. Their order is randomized, with only the last
        # supplying scores. During warm-up use each path for scoring once.
        for order,m in enumerate(rng.permutation(choices)):
            m=str(m)
            pp=paths[::(1 if (trial+(order if trial>=0 else 0))%2==0 else -1)]
            for path in pp:
                sync()
                events[0].record()
                t=tick();graphs[m,path].launch(stream=cp.cuda.Stream.null)
                events[1].record();events[1].synchronize()
                wall=(tick()-t)/1e6
                if trial>=0:wf.writerow([i,sample,m,path,order,ev(0,1),wall])
            events[0].record()
            t=tick()
            if m=='base':
                partition((2,),(256,),(meta,I(L),pos,g.pages,I(n),I(cap),om,en,counts))
            else:
                ends((2,),(256,),(om,I(L),en,counts))
            events[1].record()
            tiles=counts.get();prepwall=(tick()-t)/1e6
            prep=ev(0,1)
            assert tiles.min()>0 and tiles.max()<=len(tmp)
            lens=om[:,:,1].sum(1).get()
            assert all(lens[j]==int(pairtruth[i,j]['pairs' if m in ('fused','head') else 'records']) for j in range(2))
            args=[(g.query,om[j],en[j],I(L),tmp,pos if m=='base' else packed,g.inv,g.slot) for j in range(2)]
            g.cold.fill(19);sync()
            events[0].record()
            for j in range(2):
                tile((int(tiles[j]),),(256,),(ptr[j],*args[j]));events[j*4+1].record()
                reduced((nl,),(128,),(tmp,en[j],cands));events[j*4+2].record()
                merge((64,),(128,),(cands,qe,seed if not j else state[0],state[j]));events[j*4+3].record()
                release((1,),(1,),(flag,I(j+1)));events[j*4+4].record()
            for j in range(2):
                hot((int(tiles[j]),),(256,),(warm_data,*args[j]));events[9+j].record()
            events[10].synchronize()
            ans=state[1].get().astype('i4')
            assert np.array_equal(ans,ref) and flag.get()[0]==2,(i,m,path,np.where(ans!=ref))
            if trial<0:
                hits=int((ans[:,:,None]==truth[lo:lo+64,None,:]).any(-1).sum())
                if (m,path) not in checks:
                    verify(m,path,i,pages,ans,lens,tiles,hits)
                    cases.append([i,rep,lo,cfgm.index(m),paths.index(path),hits])
                    result.append(ans);checks[m,path]=1
            else:
                for j in range(2):
                    a=j*4
                    ws.writerow([i,sample,m,path,j,order,lens[j],tiles[j],prep,prepwall,ev(a,a+1),ev(8+j,9+j),ev(a+1,a+2),ev(a+2,a+3),ev(a+3,a+4)])
    assert len(checks)==2*len(cfgm),checks
    peak=max(peak,mem())
    for f in (ff,fs,fc):f.flush()
    print('batch',i,'peak',peak,'n',n,'pairs',r['pairs'],flush=True)
for r in batches[:1] if smoke else batches:run(r)
for f in (ff,fs,fc):f.close()
np.savez_compressed(out/'answers.npz',cases=cases,answers=np.stack(result),peak=peak)
print('verified',len(cases),'paths',len(cases)*64,'answers',flush=True)
sync();graphs.clear();os.close(g.fd);del g,stream;gc.collect();sync()
