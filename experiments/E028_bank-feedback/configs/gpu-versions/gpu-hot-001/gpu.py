"""E028. GPU bit-plane replay on the E025 physical posting and page fixture."""
from pathlib import Path
import os,sys,csv,json,hashlib
import numpy as np
import cupy as cp
E=Path(__file__).resolve().parents[1]
def exp(n):return next(E.parent.glob('E%03d_*'%n))
sys.path.insert(0,str(exp(16)/'code'))
from bench import FRONTIER,BASE,physical_index,active,ranks,answers,truth,q,mem,sync
out=Path(sys.argv[1]);smoke='smoke' in sys.argv
cfg=json.loads((E/'configs/gpu.json').read_text())
rng=np.random.default_rng(cfg['gpu_seed'])
modes=[0]+cfg['prefix_bytes'];I=np.int32;cap=cfg['slab_pages'];lim=2*cap;L=cfg['max_lists']
assert cfg['guard_multiplier']==1.0001 and cfg['guard_add']==1e-7
eref=exp(25)/'results/gpu-001/raw'
ekeys=np.load(eref/'trace.npz')['keys'][:,0]
emasks=np.memmap(eref/'masks.u8','u1','r').reshape(6,-1)[0]
epages=np.memmap(eref/'old.pages.i32','<i4','r')
batches=json.loads((exp(20)/'results/owners-001/raw/summary.json').read_text())['batches']
batches=batches[:1] if smoke else batches
total=sum(r['n'] for r in batches);cuts=np.cumsum([0]+[r['n'] for r in batches])
def zeros(shape,dtype):return cp.zeros(shape,dtype)
def empty(shape,dtype):return cp.empty(shape,dtype)
def sha(arr):return hashlib.sha256(arr.tobytes()).hexdigest()
src='\n'.join(p.read_text() for p in [FRONTIER/'spann30_query.cu',exp(8)/'code/layout.cu',exp(13)/'code/select.cu',
       exp(18)/'code/stream.cu',exp(21)/'code/front.cu',exp(22)/'code/fuse.cu',exp(22)/'code/split.cu',exp(23)/'code/filter.cu',exp(25)/'code/shared.cu',E/'code/prefix.cu'])
# Specialize only the distance load and header, keeping E008 Top-K unchanged.
old=(exp(8)/'code/layout.cu').read_text()
scorer=old[old.index('extern "C" __global__ void indirect_top'):]
scorer=scorer.replace('void indirect_top(','void decoded_top(').replace('const int* slot) {','const int* slot, int bits) {')
start=scorer.index('            const half* vector')
end=scorer.index('            if (t % 32 == 0) scores[row]')
scorer=scorer[:start]+"""
            const unsigned short* page = reinterpret_cast<const unsigned short*>(packed)
                                              + size_t(slot[p>>2]-m.x)*2048;
            float d = packed_dist(page,p&3,bits,q+m.z*512);
"""+scorer[end:]
src+='\n'+scorer
old='make_int4(0,counts[h],i/35,off[h])'
assert src.count(old)==1
src=src.replace(old,'make_int4(i,counts[h],i/35,off[h])')
old='reinterpret_cast<const half*>(packed + layout_byte_offset(p, slot))'
assert src.count(old)==1
src=src.replace(old,'reinterpret_cast<const half*>(packed + (layout_byte_offset(p, slot) - size_t(m.x)*4096))')
mod=cp.RawModule(code=src,options=('-std=c++17',))
names='head_scores pack_meta mark_pages count_words scan_blocks emit_pages stage_chunk split_lists compact_ends audit_refs tally_slots slot_prefix mask_rows publish indirect_top list_top update_top release_slot repack test_prefix pack_prefix emit_suffix decoded_top'
kernels={name:mod.get_function(name) for name in names.split()}
print('compiler', {k:v.attributes['num_regs'] for k,v in kernels.items()},flush=True)
dir=np.load(BASE/'directory.npz')
off=dir['record_offsets'].astype('i4');lens=np.diff(off);ids=dir['heads'].astype('u4');offsets=dir['offsets'].astype('i8')
assert int(lens.max())<=4096 and len(ids)==111727
# Unmodified E004 single-copy layout and physically sorted postings.
layout={};pp,inv0=physical_index(off)
post=np.fromfile(BASE/'posting_ids.i32','<i4')
assert np.array_equal(inv0[pp],post)
for name in cfg['layouts']:
    sr=pp.copy()
    for a,b in zip(off,off[1:]):sr[a:b].sort()
    layout[name]=(pp,cp.asarray(sr),cp.asarray(inv0))
    print(name,'positions',sha(sr),flush=True)
del sr,post,inv0
bits=empty(234375,'u4');local=empty(234375,'i4');sums=empty(917,'i4');size=sums[916:]
pages=empty(lim,'i4');slot=empty(7500000,'i4');query=empty((64,512),'f4')
meta=zeros((L,4),'i4');part=empty((2,L,4),'i4');filtered=empty((L,4),'i4')
en=empty((2,L),'i4');counts=empty(2,'i4');qe=empty(64,'i4')
compact=empty(L*4096,'i4');rank=empty((64,35),'u4');on=empty((64,35),'u1')
dist=empty((64,35),'f4');hcounts=cp.asarray(lens);hoff=cp.asarray(off)
heads=cp.asarray(np.fromfile(BASE/'index/SPTAGHeadVectors.bin','<f4',offset=8).reshape(-1,512).astype('f2'))
seed=empty((64,10),'u8');state=empty((2,64,10),'u8')
flag=zeros(1,'i4');tmp=empty((80000,10),'u8');cands=empty((L,10),'u8')
sq=empty((lim,4),'i4');masks=zeros(lim,'u4');block=empty((2,1025),'i4');epoch=cp.ones(1,'i4');bell=empty((2,4),'i4')
cold=empty(64<<20,'u1');written=empty(937500,'u4')
keep=empty(L*4096,'u1');live_ends=empty(L,'i4');live_count=empty(1,'i4')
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
    emit()
    assert size.get()[0]==n and cap<n<=lim
    reference=pages[:n].get()
    assert np.array_equal(epages[cuts[b]:cuts[b+1]],reference)
    stage(h,images)
    mask=masks[:n].get().astype('u1')
    assert np.array_equal(mask,emasks[cuts[b]:cuts[b+1]])
    assert np.bitwise_count(written.get()).sum()==rec['distinct']
    return n,reference,mask
ev=[cp.cuda.Event() for _ in range(14)]
def elapsed(a,b):return float(cp.cuda.get_elapsed_time(ev[a],ev[b]))
def emit():
    bits.fill(0)
    kernels['mark_pages']((L,),(256,),(meta,pos,bits))
    kernels['count_words']((916,),(256,),(bits,local,sums))
    kernels['scan_blocks']((1,),(1024,),(sums,))
    kernels['emit_pages']((916,),(256,),(bits,local,sums,pages,slot))
    masks.fill(0)
    kernels['mask_rows']((L,),(256,),(meta,pos,slot,masks))
    kernels['split_lists'](((L+127)//128,),(128,),(meta,pos,pages,I(L),part))
    kernels['compact_ends']((2,),(256,),(part,I(L),en,counts))
def feedback(j,nb,nt):
    a=j*cap;z=a+cap
    cold.fill(23);sync()
    ev[0].record();masks[a:z].fill(0)
    kernels['test_prefix']((nt,),(256,),(ptr[j],part[j],en[j],I(L),pos,slot,query,seed,I(nb),keep,masks[a:z]))
    ev[1].record()
    kernels['pack_prefix']((L,),(256,),(part[j],pos,keep,filtered,compact))
    kernels['compact_ends']((1,),(256,),(filtered,I(L),live_ends,live_count))
    ev[2].record()
    kernels['tally_slots']((1024,),(512,),(masks[a:z],block[j]))
    kernels['slot_prefix']((1,),(1024,),(block[j],))
    kernels['emit_suffix']((1024,),(512,),(pages[a:z],masks[a:z],block[j],I(a),I(nb),sq[a:z]))
    kernels['publish']((1,),(1,),(block[j,1024:],bell[j],epoch))
    ev[3].record();ev[3].synchronize()
    actual=int(live_count.get()[0])
    assert 0<actual<=nt
    return actual,[elapsed(k,k+1)*1000 for k in range(3)]
def score(j,nb,nt,nl,pre):
    m,ends,p=(filtered,live_ends,compact) if nb else (part[j],en[j],pos)
    arg=(ptr[j],query,m,ends,I(L),tmp,p,inv,slot)
    cold.fill(19);sync();ev[0].record()
    if nb:kernels['decoded_top']((nt,),(256,),(*arg,I(nb)))
    else:kernels['indirect_top']((nt,),(256,),arg)
    ev[1].record()
    kernels['list_top']((nl,),(128,),(tmp,ends,cands));ev[2].record()
    kernels['update_top']((64,),(128,),(cands,qe,pre,state[j]));ev[3].record()
    kernels['release_slot']((1,),(1,),(flag,I(j+1)));ev[4].record();ev[4].synchronize()
    return [elapsed(k,k+1)*1000 for k in range(4)]

def mapping(file,dtype):
    path=out/file
    assert not path.exists()
    return np.memmap(path,dtype=dtype,mode='w+',shape=(int(total),))
if __name__=="__main__":
    ma={P:mapping(f'p{P}.u8','u1') for P in modes[1:]}
    rc={P:mapping(f'r{P}.u16','<u2') for P in modes[1:]}
    keys=np.zeros((len(batches),len(modes),3,64,10),'u8')
first=np.array([0]+[(x&-x).bit_length()-1 for x in range(1,16)])
width=np.array([0]+[x.bit_length()-first[x] for x in range(1,16)])
def audit(b,P,j,n,ref,base):
    a=j*cap;z=min(n,a+cap);nb=P//64
    cur=masks[a:z].get()
    assert ((cur&~base[a:z].astype('u4'))==0).all()
    check.fill(0);refs.fill(0)
    kernels['audit_refs']((L,),(256,),(filtered,compact,slot,check,refs,bad))
    assert bad.get()[0]==0 and np.array_equal(cur,check[a:z].get())
    mult=refs[a:z].get();assert mult.max()<65536
    assert np.array_equal(cur>0,mult>0)
    ii=np.flatnonzero(cur)
    assert np.array_equal(bell[j].get(),[1,len(ii),len(ii),0])
    cmd=sq[a:a+len(ii)].get()
    assert np.array_equal(cmd[:,0],ref[ii+a]) and np.array_equal(cmd[:,1],ii+a)
    assert np.array_equal(cmd[:,2],4*nb+first[cur[ii]]*(16-nb))
    assert np.array_equal(cmd[:,3],width[cur[ii]]*(16-nb))
    ma[P][cuts[b]+a:cuts[b]+z]=cur;rc[P][cuts[b]+a:cuts[b]+z]=mult
    return len(ii),int(mult.sum())
def run(b,images,writer):
    n,ref,base=setup(b,'old',images)
    nl=batches[b]['lists'];nt=counts.get();assert max(nt)<len(tmp) and min(nt)>0
    assert np.array_equal(seed.get(),ekeys[b,0])
    keys[b,:,0]=seed.get()
    # Order across batches is randomized. For a given P use the same page
    # fixture for all repetitions. Formatting is outside measured intervals.
    order=rng.permutation(modes).tolist()
    nb=0;timing={};rows={}
    reps=1 if smoke else cfg['repeats']
    for P in order:
        idx=modes.index(P)
        if nb or P:kernels['repack']((int(n),),(128,),(landed,I(nb),I(P//64)))
        nb=P//64
        for j in range(2):
            for trial in range(-cfg['warmups'],reps):
                tiles,fees=feedback(j,nb,int(nt[j])) if nb else (int(nt[j]),[0.]*3)
                scoretime=score(j,nb,tiles,nl,state[0] if j else seed)
                val=state[j].get()
                assert np.array_equal(val,ekeys[b,j+1]),(b,P,j,trial,'ordered keys')
                if j:assert np.array_equal(val.astype('i4'),answers[b*64:b*64+64])
                if trial==-1:
                    keys[b,idx,j+1]=val
                    rows[P,j]=audit(b,P,j,n,ref,base) if nb else (min(n-j*cap,cap),int(part[j,:,1].sum().item()))
                if trial>=0:timing[P,j,trial]=fees,scoretime,tiles
    for (P,j,t),(fees,scoretime,tiles) in timing.items():
        writer.writerow([b,j,P,t,sum(fees),sum(scoretime),sum(timing[0,j,t][1]),*fees,*scoretime,tiles,*rows[P,j]])
    print('batch',b,'peak',mem(),'pages',[sum(rows[P,j][0] for j in range(2)) for P in modes],flush=True)
if __name__=="__main__":
    with (out/'timing.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('batch seg P trial feedback_us score_us base_us bound_us compact_us publish_us distance_us list_us merge_us release_us tiles pages refs'.split())
        for ib in range(1 if smoke else 16):
            group=[ib] if smoke else [ib,ib+16]
            images=fixture(group)
            for b in group:
                run(b,images,writer)
                f.flush()
            del images
    for a in [*ma.values(),*rc.values()]:a.flush()
    np.save(out/'keys.npy',keys)
    np.save(out/'cuts.npy',cuts)
    sync();os.close(fd)
    print('verified',len(batches),len(modes),'ordered answers and masks',flush=True)
