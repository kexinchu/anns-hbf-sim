"""E023. Compute page decisions on GPU and score real FP16 vectors; disk is a fixture."""
from pathlib import Path
import os,sys,csv,json,hashlib
from time import perf_counter_ns as tick
import numpy as np
import cupy as cp
E=Path(__file__).resolve().parents[1]
def exp(n):return next(E.parent.glob('E%03d_*'%n))
sys.path.insert(0,str(exp(16)/'code'))
from bench import FRONTIER,BASE,physical_index,active,ranks,answers,truth,q,mem,sync
out=Path(sys.argv[1]);idx=E/'results'/sys.argv[2]/'raw';smoke='smoke' in sys.argv
cfg=json.loads((E/'configs/grid.json').read_text())
rng=np.random.default_rng(cfg['gpu_seed']+int('second' in sys.argv))
modes=cfg['modes'];I=np.int32;cap=cfg['slab_pages'];lim=2*cap;L=cfg['max_lists']
batches=json.loads((exp(20)/'results/owners-001/raw/summary.json').read_text())['batches']
d=np.load(exp(16)/'results/gpu-001/raw/trace.npz')['data'].astype('i8')
orig=np.memmap(exp(16)/'results/gpu-001/raw/pages.i32','<i4','r')
batches=batches[:1] if smoke else batches
total=sum(r['n'] for r in batches);cuts=np.cumsum([0]+[r['n'] for r in batches])
def zeros(shape,dtype):return cp.zeros(shape,dtype)
def empty(shape,dtype):return cp.empty(shape,dtype)
def sha(arr):return hashlib.sha256(arr.tobytes()).hexdigest()
src='\n'.join(p.read_text() for p in [FRONTIER/'spann30_query.cu',exp(8)/'code/layout.cu',exp(13)/'code/select.cu',
       exp(18)/'code/stream.cu',exp(21)/'code/front.cu',exp(22)/'code/fuse.cu',exp(22)/'code/split.cu',E/'code/filter.cu'])
# The otherwise unused first column of each compact list identifies its pivot.
old='make_int4(0,counts[h],i/35,off[h])'
assert src.count(old)==1
src=src.replace(old,'make_int4(i,counts[h],i/35,off[h])')
old='packed + layout_byte_offset(p, slot)'
expr='(layout_byte_offset(p, slot) - size_t(m.x)*4096)'
def module(offset):return cp.RawModule(code=src.replace(old,'packed + '+offset),options=('-std=c++17',))
mod=module(expr);hotmod=module('('+expr+' & ((1ull<<20)-1))')
hot=hotmod.get_function('indirect_top')
names='head_scores pack_meta mark_pages count_words scan_blocks emit_pages stage_chunk split_lists compact_ends project96 test_rows tally_slots slot_prefix emit_live mask_rows submit_range publish indirect_top list_top update_top release_slot'
kernels={name:mod.get_function(name) for name in names.split()}
dir=np.load(BASE/'directory.npz')
off=dir['record_offsets'].astype('i4');lens=np.diff(off);ids=dir['heads'].astype('u4');offsets=dir['offsets'].astype('i8')
assert int(lens.max())<=4096 and len(ids)==111727
pp,inv0=physical_index(off)
rad=np.fromfile(idx/'radius.f16','<f2')
assert len(rad)==len(pp) and np.isfinite(rad).all()
sr=pp.copy()
for a,b in zip(off,off[1:]):
    order=np.argsort(pp[a:b]);sr[a:b]=pp[a:b][order];rad[a:b]=rad[a:b][order]
print('sorted posting / radius pairs',len(rad),flush=True)
pos=cp.asarray(sr);inv=cp.asarray(inv0);radius=cp.asarray(rad);del rad,inv0
basis=cp.asarray(np.load(idx/'basis.npy'));assert basis.shape==(96,512) and basis.dtype==cp.float32
codes=empty(30_000_000*14,'u4')
rawcodes=np.memmap(idx/'index.bin','<u4','r')
assert rawcodes.shape==codes.shape
for a in range(0,len(codes),1<<23):codes[a:a+(1<<23)].set(rawcodes[a:a+(1<<23)])
del rawcodes
# Common service metadata. Omit unused graph fixture and stage in small chunks.
bits=empty(234375,'u4');local=empty(234375,'i4');sums=empty(917,'i4');size=sums[916:]
pages=empty(lim,'i4');slot=empty(7500000,'i4');query=empty((64,512),'f4');projected=empty((64,96),'f4')
meta=zeros((L,4),'i4');part=empty((2,L,4),'i4');om=empty((2,L,4),'i4')
en=empty((2,L),'i4');counts=empty(2,'i4');qe=empty(64,'i4')
compact=empty(L*4096,'i4');rank=empty((64,35),'u4');on=empty((64,35),'u1')
dist=empty((64,35),'f4');hcounts=cp.asarray(lens);hoff=cp.asarray(off)
hx=np.fromfile(BASE/'index/SPTAGHeadVectors.bin','<f4',offset=8).reshape(-1,512).astype('f2')
# Copy just the selected 64*35 archived heads into a contiguous scoring fixture.
selheads=empty((L,512),'f2');arange=cp.arange(L,dtype='u4')
seed=empty((64,10),'u8');state=empty((2,64,10),'u8');oracle=empty((64,10),'u8')
flag=zeros(1,'i4');tmp=empty((80000,10),'u8');cands=empty((L,10),'u8')
sq=empty((lim,4),'i4');masks=zeros(lim,'u4');block=empty((2,1025),'i4');epoch=cp.ones(1,'i4');bell=empty((2,4),'i4')
cold=empty(64<<20,'u1');warm=empty(1<<20,'u1');written=empty(937500,'u4')
buf=empty(48<<20,'u1');origpos=empty(1<<16,'i4');plan=empty((128,4),'i4')
landed=empty(lim*4096,'u1')
ptr=[landed[:cap*4096],landed[cap*4096:]]
print('CUDA',cp.cuda.runtime.runtimeGetVersion(),'CuPy',cp.__version__,'NumPy',np.__version__,'setup',mem(),flush=True)
# Cache only original posting lists of the two matching repeats, never timings.
fd=os.open(BASE/'posting.f16.img',os.O_RDONLY)
def fixture(jj):
    hs=np.unique(np.concatenate([ranks[64*j:64*j+64][active[64*j:64*j+64]] for j in jj]))
    hold={}
    for h in hs:os.posix_fadvise(fd,int(offsets[h])*4096,int(offsets[h+1]-offsets[h])*4096,os.POSIX_FADV_WILLNEED)
    for h in hs:
        a=int(offsets[h])*4096;length=int(offsets[h+1]-offsets[h])*4096
        hold[h]=os.pread(fd,length,a)
        assert len(hold[h])==length
    return hold
hostbuf=np.frombuffer(cp.cuda.alloc_pinned_memory(buf.size),'u1')
def stage(hs,images):
    written.fill(0);parts=[];n=0;k=0
    origcpu=np.empty(len(origpos),'i4')
    def issue():
        if not parts:return
        buf[:n].set(hostbuf[:n]);origpos[:k].set(origcpu[:k]);plan[:len(parts)].set(np.asarray(parts,dtype='i4'))
        kernels['stage_chunk']((len(parts),),(256,),(buf,plan,origpos,slot,written,landed))
        sync()
    for h in np.unique(hs):
        a,b=off[h:h+2];image=images[h]
        if n+len(image)>len(buf) or len(parts)==len(plan) or k+b-a>len(origcpu):
            issue();parts=[];k=0;n=0
        hostbuf[n:n+len(image)]=np.frombuffer(image,'u1')
        origcpu[k:k+b-a]=pp[a:b]
        parts.append((n//4096,b-a,0,k));k+=b-a;n+=len(image)
    issue()
def setup(j,images):
    r=batches[j];n=r['n'];i=r['i'];lo=r['lo']
    ix=slice(j*64,j*64+64);h=ranks[ix][active[ix]]
    rank.set(ranks[ix]);on.set(active[ix].astype('u1'));query.set(np.ascontiguousarray(q[lo:lo+64]))
    selheads.set(np.ascontiguousarray(hx[ranks[ix].ravel()]))
    kernels['head_scores']((5,64),(256,),(selheads,query,arange,I(35),dist))
    seed.set((dist[:,:10].get().copy().view('u4').astype('u8')<<32)|ids[ranks[ix][:,:10]])
    kernels['pack_meta']((1,),(256,),(rank,on,hcounts,hoff,meta,qe))
    bits.fill(0);kernels['mark_pages']((L,),(256,),(meta,pos,bits))
    kernels['count_words']((916,),(256,),(bits,local,sums));kernels['scan_blocks']((1,),(1024,),(sums,))
    assert size.get()[0]==n and cap<n<=lim
    kernels['emit_pages']((916,),(256,),(bits,local,sums,pages,slot))
    kernels['split_lists'](((L+127)//128,),(128,),(meta,pos,pages,I(L),part))
    assert np.array_equal(meta[:len(h),0].get(),np.where(active[ix].ravel())[0])
    assert np.array_equal(qe.get(),np.cumsum(active[ix].sum(1)))
    reference=orig[d[i,20]:d[i,20]+n]
    assert np.array_equal(reference,pages[:n].get())
    stage(h,images)
    mask=np.fromfile(exp(20)/f'results/owners-001/raw/{i}.mask.u8','u1')
    assert np.bitwise_count(written.get()).sum()==r['distinct']
    rows=np.flatnonzero((mask[:4096,None]&(1<<np.arange(4)))!=0)[:1024]
    warm[:]=landed.reshape(-1,1024)[cp.asarray(rows)].ravel()
    assert cp.isfinite(warm.view('f2')).all().item()
    return n,reference,mask
# Timing begins after the common E022 page/slot mapping and parallel split.
# Those are retained in the total price. All graph passes write actual SQs.
graphs={};stream=cp.cuda.Stream(non_blocking=True)
ev=[cp.cuda.Event() for _ in range(14)]
def elapsed(a,b):return float(cp.cuda.get_elapsed_time(ev[a],ev[b]))
def suffix(kind,start,end,span):
    if kind=='base':
        if span:
            masks.fill(0);kernels['mask_rows']((L,),(256,),(meta,pos,slot,masks))
        kernels['submit_range']((lim//256,),(256,),(pages,size,masks,sq,epoch,I(span)))
        kernels['publish']((1,),(1,),(size,bell[0],epoch))
        return
    pca=kind.startswith('pca')
    if pca and start==0:
        kernels['project96']((12,64),(256,),(query,basis,projected))
    current=oracle if kind.endswith('oracle') else (state[0] if start else seed)
    for j in range(start,end):
        a=j*cap;b=a+cap
        masks[a:b].fill(0)
        kernels['test_rows']((L,),(256,),(meta,part[j],pos,inv,slot,radius,dist,projected,codes,
                                current,I(pca),I(j),om[j],compact,masks))
        kernels['tally_slots']((1024,),(512,),(masks[a:b],block[j]))
        kernels['slot_prefix']((1,),(1024,),(block[j],))
        kernels['emit_live']((1024,),(512,),(pages[a:b],masks[a:b],block[j],I(a),I(span),sq[a:b]))
        kernels['publish']((1,),(1,),(block[j,1024:],bell[j],epoch))
def capture():
    for mode in modes+['tri_oracle','pca_oracle']:
        for start,end in ([(0,1),(1,2)] if mode.endswith('_fb') else [(0,2)]):
            for span in ([True] if mode.endswith('oracle') else [False,True]):
                with stream:
                    stream.begin_capture();suffix(mode,start,end,span)
                    graphs[mode,start,span]=stream.end_capture()
def validate(mode,start,n,ref,span):
    b=bell.get()
    if mode=='base':
        assert np.array_equal(b[0],[1,n,n,0])
    for j in ([start] if mode.endswith('_fb') else [0,1]):
        a=j*cap;z=min(a+cap,n)
        if mode=='base':
            ii=np.arange(a,z);m=masks[a:z].get() if span else None
        else:
            slotmask=masks[a:z].get()
            ii=np.flatnonzero(slotmask)+a;m=slotmask[slotmask>0]
            assert len(ii)>0 and np.array_equal(b[j],[1,len(ii),len(ii),0])
        cmd=sq[a:a+len(ii)].get()
        if span:
            assert (m>0).all() and (m<=15).all()
            tab=np.array([0]+[(((k&-k).bit_length()-1)<<3)+(k.bit_length()-(k&-k).bit_length()+1) for k in range(1,16)])
            expect=(ref[ii]<<5)|tab[m]
        else:expect=ref[ii]
        assert np.array_equal(cmd[:,0],expect) and np.array_equal(cmd[:,1],ii) and (cmd[:,2:]==1).all()
def launch(mode,start,span):
    cold.fill(23);sync()
    ev[0].record();t=tick()
    graphs[mode,start,span].launch(stream=cp.cuda.Stream.null)
    ev[1].record();ev[1].synchronize()
    return elapsed(0,1),(tick()-t)/1.e6
def plan_ends(mode,start,jobs):
    # Counts come back through the original compact D2H transfer, repeated
    # only for gated issue. The extra transfer is separately charged.
    meta_in=(part if mode=='base' else om)[start:]
    t=tick();ev[0].record()
    kernels['compact_ends']((jobs,),(256,),(meta_in,I(L),en[start:],counts[start:]))
    ev[1].record();got=counts[start:start+jobs].get();wall=(tick()-t)/1.e6
    assert got.min()>0 and got.max()<len(tmp)
    return got,elapsed(0,1),wall
def score(mode,j,tiles,nl):
    arg=(query,(part if mode=='base' else om)[j],en[j],I(L),tmp,pos if mode=='base' else compact,inv,slot)
    cold.fill(19);sync();ev[0].record()
    kernels['indirect_top']((int(tiles),),(256,),(ptr[j],*arg));ev[1].record()
    kernels['list_top']((nl,),(128,),(tmp,en[j],cands));ev[2].record()
    kernels['update_top']((64,),(128,),(cands,qe,seed if not j else state[0],state[j]));ev[3].record()
    kernels['release_slot']((1,),(1,),(flag,I(j+1)));ev[4].record()
    hot((int(tiles),),(256,),(warm,*arg));ev[5].record();ev[5].synchronize()
    return [elapsed(k,k+1) for k in range(5)]
def output(name,fields):
    f=(out/name).open('x',newline='');w=csv.writer(f);w.writerow(fields.split());return f,w
ft,wt=output('timing.csv','b i trial mode j jobs full_ms full_wall span_ms span_wall prep_ms prep_wall records tiles cold_ms list_ms merge_ms release_ms hot_ms')
fc,wc=output('counts.csv','b i mode j pages rows records span_rows masks_sha refs_sha')
fo,wo=output('limit.csv','b i mode j pages rows')
def mapping(name,dtype):
    file=out/name;assert not file.exists()
    return np.memmap(file,dtype=dtype,mode='w+',shape=(len(modes),int(total)))
ma=mapping('masks.u8','u1');rc=mapping('refs.u16','<u2')
keys=np.zeros((len(batches),len(modes),3,64,10),dtype='u8')
def record(b,mode,n,ref,baseline):
    k=modes.index(mode);cur=masks[:n].get()
    assert np.array_equal(cur,baseline) if not k else ((cur&~baseline)==0).all()
    src=part.get() if not k else om.get()
    dense=sr if not k else compact.get()
    for j in range(2):
        a=j*cap;z=min(n,a+cap);orig=part[j].get()
        seg=src[j]
        assert np.array_equal(orig[:,2],seg[:,2]) and np.all((seg[:,1]>=0)&(seg[:,1]<=orig[:,1]))
        p=np.concatenate([dense[o:o+r] for _,r,_,o in seg if r])
        ii=np.searchsorted(ref,p>>2)
        assert ii.min()>=a and ii.max()<z and np.array_equal(ref[ii],p>>2)
        refs=np.bincount(ii-a,minlength=z-a)
        assert refs.max()<65536
        refs=refs.astype('<u2')
        mask=cur[a:z].astype('u1')
        check=np.zeros(z-a,dtype='u1')
        np.bitwise_or.at(check,ii-a,(1<<(p&3)).astype('u1'))
        assert np.array_equal(mask,check)
        ma[k,cuts[b]+a:cuts[b]+z]=mask;rc[k,cuts[b]+a:cuts[b]+z]=refs
        width=np.array([0]+[x.bit_length()-(x&-x).bit_length()+1 for x in range(1,16)])
        wc.writerow([b,batches[b]['i'],mode,j,np.count_nonzero(mask),np.bitwise_count(mask).sum(),len(p),
                     width[mask].sum(),sha(mask),sha(refs)])
def run(b,images):
    r=batches[b];n,ref,baseline=setup(b,images)
    if not graphs:capture()
    i=r['i'];nl=r['lists'];ix=slice(b*64,b*64+64)
    for trial in range(-cfg['warmups'],1 if smoke else cfg['repeats']):
        order=modes if trial==-cfg['warmups'] else rng.permutation(modes)
        for mode in order:
            mode=str(mode);k=modes.index(mode);gated=mode.endswith('_fb')
            for j in range(2):
                full=fw=span=sw=prep=pw=0.;jobs=0
                if not j or gated:
                    jobs=1 if gated else 2
                    # During the first warmup verify both encodings; later
                    # randomize their order. No subsequent head threshold
                    # is available until state[0] has actually been computed.
                    order2=[False,True] if trial<0 else rng.permutation(2)
                    for f in order2:
                        ts,wall=launch(mode,j,bool(f))
                        if f:span,sw=ts,wall
                        else:full,fw=ts,wall
                        if trial==-cfg['warmups']:validate(mode,j,n,ref,bool(f))
                    tiles,prep,pw=plan_ends(mode,j,jobs)
                t=int(tiles[0 if gated else j])
                fees=score(mode,j,t,nl)
                assert flag.get()[0]==j+1
                nr=int((part if mode=='base' else om)[j,:,1].sum().item())
                if trial>=0:wt.writerow([b,i,trial,mode,j,jobs,full,fw,span,sw,prep,pw,nr,t,*fees])
            result=state.get()
            assert np.array_equal(result[1].astype('i4'),answers[ix]),(b,mode,trial,'final')
            if trial==-cfg['warmups']:
                if not k:oracle[:]=state[1]
                keys[b,k,0]=seed.get();keys[b,k,1:]=result
                record(b,mode,n,ref,baseline)
            assert np.array_equal(result,keys[b,0,1:]),(b,mode,trial,'ordered stage key mismatch')
    for mode in ('tri_oracle','pca_oracle'):
        launch(mode,0,True)
        for j in range(2):
            v=masks[j*cap:min(n,(j+1)*cap)].get()
            wo.writerow([b,i,mode,j,np.count_nonzero(v),np.bitwise_count(v).sum()])
    for f in (fc,fo,ft):f.flush()
    print('batch',b,i,'peak',mem(),'pages',*[np.count_nonzero(ma[k,cuts[b]:cuts[b+1]]) for k in range(len(modes))],flush=True)
for ib in range(1 if smoke else 16):
    group=[ib] if smoke else [ib,ib+16]
    images=fixture(group)
    for b in group:run(b,images)
    del images
for f in (fc,fo,ft):f.close()
ma.flush();rc.flush()
np.savez_compressed(out/'trace.npz',keys=keys,cuts=cuts,peak=mem(),modes=modes)
sync();graphs.clear();os.close(fd)
print('verified',len(batches),len(modes),'ordered answers and masks',flush=True)
