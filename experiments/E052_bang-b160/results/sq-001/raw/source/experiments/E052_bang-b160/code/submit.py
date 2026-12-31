"""Run the frozen E039 FTL on GPU, retain only channel and address after validation."""
from record import *
import numpy as np
import cupy as cp
out=Path(sys.argv[1])
big=ROOT/'build/e052'/out.parent.name
big.mkdir(parents=True)
assert len(sys.argv)>2
S=ROOT/'experiments/E039_gpu-ftl-sg3/results/stable-001/raw/source/src/gpu_ftl.hpp'
K=ROOT/'experiments/E046_motivation-sg3/code/queue.cu'
module=cp.RawModule(code=S.read_text()+'\n'+K.read_text(),options=('--std=c++17',))
pub,ack=[module.get_function(name) for name in ('submit','complete')]
def gpu(p,c):
    sizes=np.diff(c);n=(sizes+255)//256
    assert sizes.min()>0 and sizes.max()<=524288 and p.max()<(1<<27)
    r=np.repeat(np.arange(len(n),dtype=np.uint32),n)
    f=(np.arange(len(r))-(n.cumsum()-n)[r])*256
    a,b,u,v=map(lambda a:cp.asarray(a,dtype=cp.uint32),[p,c,r,f])
    sq=cp.empty((len(p),4),cp.uint32)
    bells,cq=cp.zeros(len(r),cp.uint32),cp.zeros(len(r),cp.uint32)
    err=cp.zeros(1,cp.uint32)
    pub((len(r),),(256,),(a,b,u,v,sq,bells))
    ack((len(r),),(256,),(sq,b,u,v,bells,cq,err))
    assert int(err.get()[0])==0 and int(cp.sum(cq).get())==len(p) and bool(cp.all(bells==cq))
    packed=(sq[:,0]|(sq[:,2]&15)).get()
    assert np.array_equal((packed>>6)*16+(packed&15),p)
    return packed
def make(d):
    c=np.asarray(d['cuts'],np.int64)
    if 'pages' in d:return d['pages'],c
    spans=d['spans'].astype(np.int64);cs=spans[:,1].cumsum()
    assert cs[-1]==c[-1] and spans[:,1].min()>0
    p=np.ones(c[-1],np.uint32)
    p[0]=spans[0,0]
    p[cs[:-1]]=(1+spans[1:,0]-spans[:-1].sum(axis=1)).astype(np.uint32)
    p.cumsum(out=p,dtype=np.uint32)
    assert np.array_equal(p[cs-1],spans.sum(axis=1)-1)
    return p,c
for f in sorted({q for rid in sys.argv[2:] for q in (E/'results'/rid/'raw/traces').glob('*_b*.npz')}):
    manifest=json.loads((f.parents[2]/'run.json').read_text())
    assert manifest['status']=='completed' and sha(f)==manifest['raw_sha256'][rel(f.resolve())]
    with np.load(f) as z:
        if int(z.get('invalid',0)):
            print('capacity',f.stem,flush=True); continue
        p,c=make(z)
        assert p.dtype==np.uint32 and c[0]==0 and c[-1]==len(p)
        if int(z['shared_bytes'])+int(z['private_bytes'])+32*int(np.diff(c).max())>7*2**30:
            print('capacity',f.stem,flush=True);del p;continue
    path=big/(f.stem+'.u32')
    cuts=np.unique(np.r_[c,*[np.arange(a+524288,b,524288) for a,b in zip(c[:-1],c[1:]) if b-a>524288]])
    assert cuts[0]==0 and cuts[-1]==len(p)
    with path.open('xb') as stream:
        i=0
        while i+1<len(cuts):
            j=np.searchsorted(cuts,cuts[i]+4194304,'right')-1
            assert j>i
            gpu(p[cuts[i]:cuts[j]],cuts[i:j+1]-cuts[i]).tofile(stream);i=j
    obj=dict(path=rel(path),source=rel(f.resolve()),source_sha=sha(f),cuts=hashlib.sha256(c.tobytes()).hexdigest(),packed=sha(path),logical=hashlib.sha256(np.ascontiguousarray(p)).hexdigest(),pages=len(p),gpu_header=sha(S),gpu_kernel=sha(K))
    (out/(f.stem+'.json')).write_text(json.dumps(obj,indent=2))
    print(f.stem,len(p),flush=True)
    del p
