"""E024. Compute page decisions on GPU and score real FP16 vectors; disk is a fixture."""
from pathlib import Path
import os,sys,csv,json,hashlib,ctypes,subprocess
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
       exp(18)/'code/stream.cu',exp(21)/'code/front.cu',exp(22)/'code/fuse.cu',exp(22)/'code/split.cu',exp(23)/'code/filter.cu',E/'code/block.cu'])
# The otherwise unused first column of each compact list identifies its pivot.
old='make_int4(0,counts[h],i/35,off[h])'
assert src.count(old)==1
src=src.replace(old,'make_int4(i,counts[h],i/35,off[h])')
old='packed + layout_byte_offset(p, slot)'
expr='(layout_byte_offset(p, slot) - size_t(m.x)*4096)'
def module(offset):return cp.RawModule(code=src.replace(old,'packed + '+offset),options=('-std=c++17',))
mod=module(expr);hotmod=module('('+expr+' & ((1ull<<20)-1))')
hot=hotmod.get_function('indirect_top')
names='head_scores pack_meta mark_pages count_words scan_blocks emit_pages stage_chunk split_lists compact_ends audit_refs band_norms prune_blocks tally_slots slot_prefix emit_live mask_rows submit_range publish indirect_top list_top update_top release_slot'
kernels={name:mod.get_function(name) for name in names.split()}
dir=np.load(BASE/'directory.npz')
off=dir['record_offsets'].astype('i4');lens=np.diff(off);ids=dir['heads'].astype('u4');offsets=dir['offsets'].astype('i8')
assert int(lens.max())<=4096 and len(ids)==111727
# Precompute both complete permutations, with physically sorted postings.
layout={};pp,inv0=physical_index(off)
post=np.fromfile(BASE/'posting_ids.i32','<i4')
assert np.array_equal(inv0[pp],post)
for name in cfg['layouts']:
    if name=='new':
        inv0=np.fromfile(idx/'inverse.i32','<i4')
        forward=np.empty_like(inv0);forward[inv0]=np.arange(len(inv0),dtype='i4')
        pp=forward[post];assert np.array_equal(inv0[pp],post)
    sr=pp.copy()
    for a,b in zip(off,off[1:]):sr[a:b].sort()
    layout[name]=(pp,cp.asarray(sr),cp.asarray(inv0))
    print(name,'positions',sha(sr),flush=True)
del sr,post,inv0,forward
rad=np.fromfile(exp(23)/'results/index-003/raw/radius.f16','<u2')
band=np.fromfile(idx/'bands.u8','u1')
assert len(band)==8*len(rad)==8*len(pp)
so=out/'materialize.so'
subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(E/'code/materialize.cpp'),'-o',str(so)],check=True)
mat=ctypes.CDLL(str(so.resolve())).materialize
mat.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*9;mat.restype=ctypes.c_int
# Full VRAM is billed by the global group counts. For calibration we load
# the active list slices for all seven alternatives, never per-query results.
stride=2600000
def pair(shape,dt):return np.empty(shape,dt),empty(shape,dt)
hi,di=pair((7,111727,4),'i4')
hl,dl=pair((7*stride,),'u2')
hr,dr=pair((7*stride,2),'u2')
hb,db=pair((7*stride,16),'u1')
def load_groups(hs,pp):
    hs=np.ascontiguousarray(np.unique(hs),'i4')
    n=int(lens[hs].sum());assert n<=stride
    count=mat(stride,len(hs),*(x.ctypes.data for x in [hs,off,pp,rad,band,hi,hl,hr,hb]))
    assert n==count
    di.set(hi);dl.set(hl);dr.set(hr);db.set(hb)
bits=empty(234375,'u4');local=empty(234375,'i4');sums=empty(917,'i4');size=sums[916:]
pages=empty(lim,'i4');slot=empty(7500000,'i4');query=empty((64,512),'f4');norm=empty((L,8),'f4')
meta=zeros((L,4),'i4');part=empty((2,L,4),'i4');filtered=empty((L,4),'i4')
en=empty((2,L),'i4');counts=empty(2,'i4');qe=empty(64,'i4')
compact=empty(L*4096,'i4');rank=empty((64,35),'u4');on=empty((64,35),'u1')
dist=empty((64,35),'f4');hcounts=cp.asarray(lens);hoff=cp.asarray(off)
heads=cp.asarray(np.fromfile(BASE/'index/SPTAGHeadVectors.bin','<f4',offset=8).reshape(-1,512).astype('f2'))
seed=empty((64,10),'u8');state=empty((2,64,10),'u8')
flag=zeros(1,'i4');tmp=empty((80000,10),'u8');cands=empty((L,10),'u8')
sq=empty((lim,4),'i4');masks=zeros(lim,'u4');block=empty((2,1025),'i4');epoch=cp.ones(1,'i4');bell=empty((2,4),'i4')
cold=empty(64<<20,'u1');warm=empty(1<<20,'u1');written=empty(937500,'u4')
buf=empty(48<<20,'u1');origpos=empty(1<<16,'i4');plan=empty((128,4),'i4')
check=empty(lim,'u4');refs=empty(lim,'u4');bad=zeros(1,'i4')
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
def setup(b,name,images):
    global pp,pos,inv
    pp,pos,inv=layout[name]
    rec=batches[b];n=rec['n'];i=rec['i'];lo=rec['lo']
    ix=slice(b*64,b*64+64);h=ranks[ix][active[ix]]
    rank.set(ranks[ix]);on.set(active[ix].astype('u1'));query.set(np.ascontiguousarray(q[lo:lo+64]))
    kernels['head_scores']((5,64),(256,),(heads,query,rank,I(35),dist))
    seed.set((dist[:,:10].get().copy().view('u4').astype('u8')<<32)|ids[ranks[ix][:,:10]])
    kernels['pack_meta']((1,),(256,),(rank,on,hcounts,hoff,meta,qe))
    assert np.array_equal(meta[:len(h),0].get(),np.where(active[ix].ravel())[0])
    assert np.array_equal(qe.get(),np.cumsum(active[ix].sum(1)))
    load_groups(h,pp)
    if name not in graphs:capture(name)
    graphs[name][0].launch(stream=cp.cuda.Stream.null);sync()
    assert size.get()[0]==n and cap<n<=lim
    reference=pages[:n].get()
    if name=='old':assert np.array_equal(orig[d[i,20]:d[i,20]+n],reference)
    else:assert (np.diff(reference)>0).all()
    stage(h,images)
    mask=masks[:n].get().astype('u1')
    original=np.fromfile(exp(20)/f'results/owners-001/raw/{i}.mask.u8','u1')
    if name=='old':assert np.array_equal(mask,original)
    assert np.array_equal(np.bincount(mask,minlength=16),np.bincount(original,minlength=16))
    assert np.bitwise_count(written.get()).sum()==rec['distinct']
    rows=np.flatnonzero((mask[:4096,None]&(1<<np.arange(4)))!=0)[:1024]
    warm[:]=landed.reshape(-1,1024)[cp.asarray(rows)].ravel()
    assert cp.isfinite(warm.view('f2')).all().item()
    return n,reference,mask
graphs={};stream=cp.cuda.Stream(non_blocking=True)
ev=[cp.cuda.Event() for _ in range(14)]
def elapsed(a,b):return float(cp.cuda.get_elapsed_time(ev[a],ev[b]))
def emit(w):
    bits.fill(0)
    kernels['mark_pages']((L,),(256,),(meta,pos,bits))
    kernels['count_words']((916,),(256,),(bits,local,sums))
    kernels['scan_blocks']((1,),(1024,),(sums,))
    kernels['emit_pages']((916,),(256,),(bits,local,sums,pages,slot))
    masks.fill(0)
    if not w:
        kernels['mask_rows']((L,),(256,),(meta,pos,slot,masks))
        kernels['submit_range']((lim//256,),(256,),(pages,size,masks,sq,epoch,I(1)))
        kernels['publish']((1,),(1,),(size,bell[0],epoch))
    else:
        kernels['band_norms']((L,),(256,),(meta,rank,heads,query,norm))
        kernels['prune_blocks']((L,),(256,),(meta,rank,di[w-1],dl,dr,db,pos,slot,dist,norm,seed,filtered,compact,masks))
        for j in range(2):
            a=j*cap;z=a+cap
            kernels['tally_slots']((1024,),(512,),(masks[a:z],block[j]))
            kernels['slot_prefix']((1,),(1024,),(block[j],))
            kernels['emit_live']((1024,),(512,),(pages[a:z],masks[a:z],block[j],I(a),I(1),sq[a:z]))
            kernels['publish']((1,),(1,),(block[j,1024:],bell[j],epoch))
    kernels['split_lists'](((L+127)//128,),(128,),(filtered if w else meta,compact if w else pos,pages,I(L),part))
def capture(name):
    graphs[name]=[]
    for w in range(8):
        with stream:
            stream.begin_capture();emit(w)
            graphs[name].append(stream.end_capture())
def launch(name,w):
    cold.fill(23);sync();ev[0].record();t=tick()
    graphs[name][w].launch(stream=cp.cuda.Stream.null)
    ev[1].record();ev[1].synchronize()
    return elapsed(0,1),(tick()-t)/1.e6
def plan_ends():
    t=tick();ev[0].record()
    kernels['compact_ends']((2,),(256,),(part,I(L),en,counts))
    ev[1].record();got=counts.get();wall=(tick()-t)/1.e6
    assert got.min()>0 and got.max()<len(tmp)
    return got,elapsed(0,1),wall
def score(w,j,tiles,nl):
    arg=(query,part[j],en[j],I(L),tmp,compact if w else pos,inv,slot)
    cold.fill(19);sync();ev[0].record()
    kernels['indirect_top']((int(tiles),),(256,),(ptr[j],*arg));ev[1].record()
    kernels['list_top']((nl,),(128,),(tmp,en[j],cands));ev[2].record()
    kernels['update_top']((64,),(128,),(cands,qe,seed if not j else state[0],state[j]));ev[3].record()
    kernels['release_slot']((1,),(1,),(flag,I(j+1)));ev[4].record()
    hot((int(tiles),),(256,),(warm,*arg));ev[5].record();ev[5].synchronize()
    return [elapsed(k,k+1) for k in range(5)]
def output(name,fields):
    f=(out/name).open('x',newline='');w=csv.writer(f);w.writerow(fields.split());return f,w
ft,wt=output('timing.csv','b i trial mode j jobs span_ms span_wall prep_ms prep_wall records tiles cold_ms list_ms merge_ms release_ms hot_ms')
fc,wc=output('counts.csv','b i mode j pages rows records span_rows masks_sha refs_sha')
pg={l:(out/(l+'.pages.i32')).open('xb') for l in cfg['layouts']}
def mapping(name,dtype):
    file=out/name;assert not file.exists()
    return np.memmap(file,dtype=dtype,mode='w+',shape=(len(modes),int(total)))
ma=mapping('masks.u8','u1');rc=mapping('refs.u16','<u2')
keys=np.zeros((len(batches),len(modes),3,64,10),dtype='u8')
width=np.array([0]+[x.bit_length()-(x&-x).bit_length()+1 for x in range(1,16)])
tab=np.array([0]+[(((k&-k).bit_length()-1)<<3)+width[k] for k in range(1,16)])
def record(b,mode,w,n,ref,baseline):
    k=modes.index(mode);cur=masks[:n].get()
    assert ((cur&~baseline.astype('u4'))==0).all()
    if not w:assert np.array_equal(cur,baseline)
    check.fill(0);refs.fill(0)
    kernels['audit_refs']((L*2,),(256,),(part,compact if w else pos,slot,check,refs,bad))
    assert bad.get()[0]==0 and np.array_equal(cur,check[:n].get())
    mult=refs[:n].get();assert mult.max()<65536
    bellval=bell.get()
    if not w:assert np.array_equal(bellval[0],[1,n,n,0])
    for j in range(2):
        a=j*cap;z=min(n,a+cap)
        mask=cur[a:z].astype('u1');count=mult[a:z].astype('<u2')
        assert np.array_equal(mask>0,count>0)
        ii=np.flatnonzero(mask)+a
        if w:assert np.array_equal(bellval[j],[1,len(ii),len(ii),0])
        cmd=sq[a:a+len(ii)].get()
        assert np.array_equal(cmd[:,0],(ref[ii]<<5)|tab[cur[ii]]) and np.array_equal(cmd[:,1],ii) and (cmd[:,2:]==1).all()
        ma[k,cuts[b]+a:cuts[b]+z]=mask;rc[k,cuts[b]+a:cuts[b]+z]=count
        wc.writerow([b,batches[b]['i'],mode,j,len(ii),np.bitwise_count(mask).sum(),count.sum(),
                    width[mask].sum(),sha(mask),sha(count)])
def run(b,name,images):
    rec=batches[b];n,ref,baseline=setup(b,name,images)
    pg[name].seek(int(cuts[b])*4);pg[name].write(ref.tobytes())
    i=rec['i'];nl=rec['lists'];ix=slice(b*64,b*64+64)
    start=-cfg['warmups']
    for trial in range(start,1 if smoke else cfg['repeats']):
        for w in (range(8) if trial==start else rng.permutation(8)):
            mode=name+'_'+str(cfg['widths'][w]);k=modes.index(mode)
            graph,wall=launch(name,w);tiles,prep,pw=plan_ends()
            for j in range(2):
                fees=score(w,j,tiles[j],nl)
                assert flag.get()[0]==j+1
                nr=int(part[j,:,1].sum().item())
                if trial>=0:wt.writerow([b,i,trial,mode,j,2 if not j else 0,*([graph,wall,prep,pw] if not j else [0.]*4),nr,tiles[j],*fees])
            result=state.get()
            assert np.array_equal(result[1].astype('i4'),answers[ix]),(b,mode,trial,'final')
            if trial==start:
                keys[b,k,0]=seed.get();keys[b,k,1:]=result
                record(b,mode,w,n,ref,baseline)
            assert np.array_equal(result,keys[b,k-w,1:]),(b,mode,trial,'stage keys')
    ft.flush();fc.flush();pg[name].flush()
    print('batch',b,name,'peak',mem(),'pages',*[np.count_nonzero(ma[t,cuts[b]:cuts[b+1]]) for t in range(k-w,k-w+8)],flush=True)
for ib in range(1 if smoke else 16):
    group=[ib] if smoke else [ib,ib+16]
    images=fixture(group)
    for b in group:
        for name in cfg['layouts'][::(-1 if (ib+b//16)%2 else 1)]:run(b,name,images)
    del images
for f in [fc,ft,*pg.values()]:f.close()
ma.flush();rc.flush()
np.savez_compressed(out/'trace.npz',keys=keys,cuts=cuts,peak=mem(),modes=modes)
sync();graphs.clear();os.close(fd)
print('verified',len(batches),len(modes),'ordered answers and masks',flush=True)
