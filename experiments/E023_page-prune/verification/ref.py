"""T065. Obtain seed, first-slab, and final keys by independent sequential CPU search."""
from pathlib import Path
from functools import lru_cache
import csv,json,hashlib,subprocess,tempfile,os,ctypes as ct,sys
import numpy as np
V=Path(__file__).resolve().parent
E=V.parent
XP=E.parent
ROOT=XP.parent
def exp(n):return next(XP.glob(f'E{n:03d}_*'))
S=ROOT/'build/tier30/spann'
DB=ROOT/'build/laion-ivf/scale/data'
FIX=exp(16)/'results/gpu-001/raw'
PRE=exp(22)/'results/parallel-001/raw'
M=30_000_000
CAP=524_288
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(v):return hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
@lru_cache(None)
def guard(p):
    u=json.loads((p.parent.parent/'run.json').read_text())
    assert u['status']=='completed' and u['exit_code']==0
    assert sha(p)==u['raw_sha256'][str(p.relative_to(ROOT))]
    return p
def getlib(source):
    with tempfile.TemporaryDirectory(dir=V) as t:
        so=Path(t)/'ref.so'
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',str(V/source),'-o',str(so)],env={**os.environ,'TMPDIR':t},check=True)
        return ct.CDLL(str(so))
trace=np.load(FIX/'trace.npz')['data'].astype('i8')
ix=np.flatnonzero((trace[:,2]==64)&(trace[:,3]==0))
ix=ix[np.lexsort((trace[ix,1],trace[ix,0]))]
assert list(trace[ix,0]*1024+trace[ix,1])==list(range(0,2048,64))
addr=np.memmap(FIX/'pages.i32','<i4','r')
def pages(i):
    start=trace[i,20]
    return addr[start:start+trace[i,13]]
def poses(post,off):
    # Sort by (low,middle,high) owner ID then original vector ID.
    cats=np.full(M,2**51-1,'u8')
    for h in range(len(off)-2,-1,-1):
        p=post[off[h]:off[h+1]]
        cats[p]=cats[p]>>17 | np.uint64(h<<34)
    pos=np.empty(M,'i4')
    pos[np.argsort(cats,kind='stable')]=np.arange(M,dtype='i4')
    assert digest(pos)==json.loads((exp(4)/'results/layout-001/raw/input-sha256.json').read_text())['tuple-slot']
    return pos
st=np.load(S/'staged/p35.npz');db=np.load(S/'directory.npz')
h=st['selected_heads'];on=st['active'];frozen=st['answers'];off=db['record_offsets']
q=np.ascontiguousarray(np.load(ROOT/'build/laion-ivf/graph-v1/query.npy')[:1024],'f4')
post=np.memmap(S/'posting_ids.i32','<i4','r')
truth=np.load(DB/'30m.gt.npy')[256:1280]
def hits(words):
    mask=(words.astype('i4')[:,:,None]==np.tile(truth,(2,1))[:,None,:]).any(2).sum(1)
    return mask
def unpack(v):return (v>>32).astype('u4').view('f4')
def head_keys(lib):
    hf=np.fromfile(S/'index/SPTAGHeadVectors.bin','<f4',offset=8).reshape(-1,512).astype('f2').astype('f4')
    assert hf.shape==(len(off)-1,512) and h.shape==(2048,35) and h.dtype==np.uint32
    rank=np.ascontiguousarray(h)
    fn=lib.at_heads;fn.argtypes=[ct.c_void_p]*4;fn.restype=None
    d=np.empty(h.shape,'f4')
    fn(*(x.ctypes.data for x in [hf,q,rank,d]))
    cap=d[:,:1]*np.float32(1.8)
    assert (np.diff(d,axis=1)>=0).all() and np.array_equal(on,((d<=cap)|(cap<=.1)) & (db['counts'][h]>0))
    key=(d[:,:10].copy().view('u4').astype('u8')<<32)|db['heads'][h[:,:10]].astype('u8')
    src=np.load(guard(exp(21)/'results/gpu-001/raw/checks.npz'))
    assert np.array_equal(key,src['span_seed'].reshape(2048,10))
    return d,key
def records():
    loc=np.zeros(2049,'i4')
    loc[1:]=np.cumsum((db['counts'][h]*on).sum(1))
    assert loc[-1]==80_870_579
    ids=np.empty(loc[-1],'i4')
    for qi in range(2048):
        ids[loc[qi]:loc[qi+1]]=np.concatenate([post[off[u]:off[u+1]] for u in h[qi,on[qi]]])
    return ids,loc
def build(target):
    lib=getlib('ref.cpp')
    hd,seed=head_keys(lib)
    pos=poses(post,off)
    ids,loc=records()
    owners=np.repeat(np.arange(2048,dtype='u2'),np.diff(loc))
    dist=np.empty(len(ids),'f4')
    fn=lib.evaluate
    fn.argtypes=[ct.c_char_p,ct.c_int,ct.c_int]+[ct.c_void_p]*4;fn.restype=None
    fn(str(DB/'30m.f16').encode(),M,len(ids),*(x.ctypes.data for x in [ids,owners,q,dist]))
    assert np.isfinite(dist).all()
    first=np.empty_like(seed);final=np.empty_like(seed)
    membership=np.zeros(len(ids),bool)
    for qi in range(2048):
        a,z=loc[qi:qi+2]
        cut=pages(ix[qi//64])[CAP]*4
        use=pos[ids[a:z]]<cut
        keys=(dist[a:z].view('u4').astype('u8')<<32)|ids[a:z].astype('u8')
        first[qi]=np.unique(np.r_[seed[qi],keys[use]])[:10]
        final[qi]=np.unique(np.r_[seed[qi],keys])[:10]
        membership[a:z]=use
    assert np.array_equal(final.astype('i4'),frozen)
    assert np.array_equal(hits(final).reshape(32,64).sum(1),trace[ix,16])
    assert np.array_equal(hits(final).reshape(2,1024).sum(1),[9735,9735])
    assert ((unpack(first)[:,-1]<=unpack(seed)[:,-1])&(unpack(final)[:,-1]<=unpack(first)[:,-1])).all()
    assert membership.sum()==43_860_066
    # Keep only compact exact-distance oracle decisions. None enter the measured online path.
    out=dict(seed=seed,first=first,final=final,heads=hd)
    for stage,keys in [('seed',seed),('first',first),('final',final)]:
        bar=unpack(keys[:,9])[owners]
        out[stage+'_candidates']=np.packbits(dist<=bar,bitorder='little')
        print(stage,'hits',hits(keys).sum(),'threshold pct',np.percentile(unpack(keys[:,9]),[0,10,50,90,100]),'viable references',(dist<=bar).sum())
    if target is not None:
        with Path(target).open('xb') as f:np.savez_compressed(f,**out)
    else:
        saved=np.load(V/'oracle.npz')
        for k in out:np.testing.assert_array_equal(out[k],saved[k])
    print('PASS 30M sequential rows, all 80870579 references, 2048 CPU Top-10 sets')
if __name__=='__main__':build(sys.argv[1] if len(sys.argv)>1 else None)
