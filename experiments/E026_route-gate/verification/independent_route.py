"""T076. Rebuild base, list, annulus and row verdicts in original posting order."""
from pathlib import Path
import ctypes as ct,csv,sys,json,subprocess,os,tempfile,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
V=Path(__file__).resolve().parent
E=V.parent
sys.path.insert(0,str(E.parent/'E025_shared-page/verification'))
from common import S,DB,ROOT,guard,rows,A,INDEX,ix,pages,read,sha
from independent import mapping
CUTS=['off','0','0.1','0.2','0.3','0.4','all']
METHODS=['list','radial','pca']
GROUPS=['all','ordinary','zero']
M=('queries','triggered','checks','lists','dropped_lists','records','pages','rows','span_rows','viable','partial_lists','active_batches')
def kernel():
    with tempfile.TemporaryDirectory(dir=V) as d:
        so=Path(d)/'check.so'
        subprocess.run(['g++','-march=native','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',str(V/'gatecheck.cpp'),'-o',str(so)],env={**os.environ,'TMPDIR':d},check=True)
        fn=ct.CDLL(str(so)).gatecheck
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*15;fn.restype=None
    return fn

def rebuild():
    fn=kernel()
    st=np.load(S/'staged/p35.npz');o=np.load(A/'oracle.npz')
    post=np.memmap(S/'posting_ids.i32','<i4','r')
    db=np.load(S/'directory.npz');off=db['record_offsets'].astype('i4')
    rank=st['selected_heads'];on=st['active']
    d2=o['heads'];tau=d2[:,9]
    f=(o['seed']>>32).astype('u4').view('<f4')
    assert np.array_equal(d2[:,:10],f)
    assert np.array_equal(st['answers'],o['final'].astype('i4'))
    assert np.array_equal(db['heads'][rank[:,:10]],o['seed'].astype('i4'))
    cap=d2[:,0:1]*np.float32(1.8)
    assert np.array_equal(on,((d2<=cap)|(cap<=.1)) & (db['counts'][rank]>0))
    assert np.array_equal(np.flatnonzero(tau==0),[471,952,1495,1976])
    queries=np.load(ROOT/'build/laion-ivf/graph-v1/query.npy')[:1024].astype('f4')
    gt=np.load(DB/'30m.gt.npy')[256:1280]
    assert (st['answers'].reshape(2,1024,10,1)==gt[None,:,None,:]).any(-1).sum((1,2)).tolist()==[9735,9735]
    sizes=np.diff(off)[rank]*on;ends=np.r_[0,np.cumsum(sizes.sum(1))]
    assert ends[-1]==80870579
    eligible=np.unpackbits(o['seed_candidates'],count=int(ends[-1]),bitorder='little')
    pos=mapping(post,off)[1]
    basis=np.load(guard(INDEX/'basis.npy'))
    code=np.memmap(guard(INDEX/'index.bin'),'u1','r')
    radius=np.memmap(guard(INDEX/'radius.f16'),'<u2','r')
    first=np.searchsorted(np.array([-1,0,.1,.2,.3,.4,np.inf],'f4'),tau).astype('u1')
    counts=np.zeros((32,3,3,7,3),'i8')
    local=np.zeros((2048,35,5),'i8')
    def work(b):
        s=slice(b*64,(b+1)*64)
        p=pages(ix[b])
        wins=eligible[ends[s.start]:ends[s.stop]]
        args=[p,pos,post,off,rank[s],on[s],wins,queries[(b%16)*64:(b%16+1)*64],basis,d2[s],code,radius,first[s],counts[b],local[s]]
        assert len(args)==15 and all(x.flags.c_contiguous for x in args)
        fn(len(p),len(wins),7,*(x.ctypes.data for x in args))
        assert np.array_equal(local[s,:,0],sizes[s])
        assert local[s,:,1].sum()==wins.sum()
        return b
    with ThreadPoolExecutor(2) as pool:
        for b in pool.map(work,range(32)):
            if b%4==3:print('PASS',b+1,'batches',flush=True)
    assert (counts[:,0,:,0,:]==counts[:,1,:,0,:]).all() and (counts[:,1,:,0,:]==counts[:,2,:,0,:]).all()
    assert (np.diff(counts,axis=3)<=0).all()
    assert (counts[:,:,1:,:,:].sum(axis=2)>=counts[:,:,0,:,:]).all()
    assert counts[:,0,0,0,0].sum()==31143678
    assert counts[:,1,0,6,0].sum()==31086076
    assert counts[:,2,0,6,0].sum()==31014852
    assert local[:,:,1].sum()==5936790
    print('PASS all 80870579 references, including 5936790 potentially winning references')
    vals=dict(counts=counts,local=local,first=first,tau=tau)
    if '--write' in sys.argv:
        with (V/'check.npz').open('xb') as f:np.savez_compressed(f,**vals)
    else:
        prior=np.load(V/'check.npz')
        for k,v in vals.items():assert np.array_equal(prior[k],v)
    return vals

def tabulate(data):
    counts,local,first,tau=[data[k] for k in ('counts','local','first','tau')]
    out={}
    for b in range(32):
        start=64*b
        for c,cohort in enumerate(GROUPS):
            q=np.arange(start,start+64)
            if c:q=q[(tau[q]==0)==(c==2)]
            length=local[q,:,0];active=length>0
            for x,name in enumerate(METHODS):
                for t,cut in enumerate(CUTS):
                    triggered=first[q]<=t
                    left=np.where(triggered[:,None],local[q,:,x+2],length)
                    checks=(length if x==2 else active)[triggered].sum()
                    vals=[len(q),triggered.sum(),checks,active.sum(),(active&(left==0)).sum(),left.sum(),*counts[b,x,c,t],local[q,:,1].sum(),((left>0)&(left<length)).sum(),int(triggered.any())]
                    key=(b,name if t else 'base',cut,cohort)
                    if key in out:assert out[key]==vals
                    out[key]=vals
    summary={}
    for (_,m,k,c),v in out.items():
        summary.setdefault((m,k,c),np.zeros(len(M),'i8'))[:] += v
    return out,summary

def compare(data,rid):
    raw=E/'results'/rid/'raw'
    recorded=np.load(guard(raw/'decisions.npz'))
    assert np.array_equal(data['tau'],recorded['tau']) and np.array_equal(data['first'],recorded['trigger'])
    local=data['local'];n=local[:,:,0];kept=local[:,:,2:]
    expected=np.column_stack([(n>0).sum(1),n.sum(1),local[:,:,1].sum(1),((kept==0)&(n[:,:,None]>0)).sum(1),
                              kept.sum(1),((kept>0)&(kept<n[:,:,None])).sum(1)])
    assert np.array_equal(recorded['work'],expected)
    print('PASS all 2048 route gates and 24576 query accounting fields')
    for table,expect in zip(['batches','summary'],tabulate(data)):
        entries=rows(guard(raw/(table+'.csv')))
        for r in entries:
            key=(r['mode'],r['cut'],r['cohort'])
            if table=='batches':key=(int(r['b']),)+key
            vals=expect.pop(key)
            for field,v in zip(M,vals):
                assert int(r[field])==v,(key,field,r[field],v)
        assert not expect
        print('PASS',table,len(entries),'rows ×',len(M),'metrics')

if __name__=='__main__':
    data=rebuild() if '--replay' in sys.argv or '--write' in sys.argv else np.load(V/'check.npz')
    if len(sys.argv)>1 and not sys.argv[1].startswith('--'):
        compare(data,sys.argv[1])
    else:
        print('mode cut cohort',*M)
        for key,v in tabulate(data)[1].items():
            if key[-1]=='ordinary':print(*key,*v)
