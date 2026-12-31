"""T061. Rebuild ownership without worker or CUDA code from E019 ordered row streams."""
from pathlib import Path
import csv,hashlib,json,sys
from functools import lru_cache
import numpy as np
V=Path(__file__).resolve().parent
E=V.parent
P=E.parent
ROOT=P.parent
O=P/'E021_software-feed'
X=ROOT/'build/tier30/spann'
FIX=P/'E016_batch-flow/results/gpu-001/raw'
REF=P/'E019_continuous-feed/results/refs-001/raw'
OWN=P/'E020_return-path/results/owners-001/raw'
C=524288
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def guard(p):
    y=json.loads((p.parent.parent/'run.json').read_text())
    assert y['status']=='completed' and y['exit_code']==0
    assert sha(p)==y['raw_sha256'][str(p.relative_to(ROOT))]
    return p
def load():
    trace=np.load(FIX/'trace.npz')
    d=trace['data']
    ix=np.flatnonzero((d[:,2]==64)&(d[:,3]==0))
    ix=ix[np.lexsort((d[ix,1],d[ix,0]))]
    assert list(d[ix,0]*1024+d[ix,1])==list(range(0,2048,64))
    return d,ix
d,ix=load()
def answers():
    a=np.load(X/'staged/p35.npz')['answers']
    assert a.shape==(2048,10) and np.array_equal(a[:1024],a[1024:])
    assert np.all(np.diff(np.sort(a,axis=1),axis=1)>0)
    t=np.load(ROOT/'build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    h=(a[:,:,None]==np.tile(t,(2,1))[:,None,:]).any(2).sum(1)
    assert np.array_equal(h.reshape(32,64).sum(1),d[ix,16]) and list(h.reshape(2,1024).sum(1))==[9735,9735]
    return a,h
def recover():
    f=np.load(X/'staged/p35.npz')
    directory=np.load(X/'directory.npz')
    sel,keep=f['selected_heads'],f['active']
    addr=np.memmap(FIX/'pages.i32','<i4','r')
    posting=np.memmap(X/'posting_ids.i32','<i4','r')
    head=np.zeros(30000000,bool)
    head[directory['heads']]=True
    nh=sum(np.count_nonzero(head[posting[x:x+1000000]]) for x in range(0,len(posting),1000000))
    print('Head IDs in posting file',nh,file=sys.stderr)
    a,h=answers()
    off=directory['record_offsets']
    s0=json.loads(guard(OWN/'summary.json').read_text())['batches']
    for b,i in enumerate(ix):
        selb=sel[b*64:b*64+64]
        active=keep[b*64:b*64+64]
        pg=int(d[i,13]); offset=int(d[i,20])
        pages=addr[offset:offset+pg]
        assert C<pg<=C*2 and np.all(np.diff(pages)>0)
        assert hashlib.sha256(pages).hexdigest()==s0[b]['page_sha256']
        with np.load(guard(REF/f'64_{i}.npz')) as z:
            end=z['ends'];slots=z['pos']
        assert np.array_equal(end,directory['counts'][selb[active]].cumsum())
        cut=np.r_[0,end[active.sum(1).cumsum()-1]]
        assert len(slots)==cut[-1]==d[i,15] and slots.min()>=0 and slots.max()<pg*4
        # OR is ordinary indexed store because each query is explicitly uniqued first.
        bits=np.zeros(pg*4,'<u8')
        digests=[hashlib.sha256(),hashlib.sha256()]
        nd=np.zeros(2,'i8')
        for q,(lo,hi) in enumerate(zip(cut,cut[1:])):
            positions=np.unique(slots[lo:hi])
            if nh or b==0:
                ids=np.unique(np.concatenate([posting[off[k]:off[k+1]] for k in selb[q][active[q]]]))
                assert len(ids)==len(positions)
                if nh:
                    assert not np.isin(directory['heads'][selb[q]],ids).any()
            bits[positions]|=np.uint64(1<<q)
            pivot=np.searchsorted(positions,4*C)
            for j,z in enumerate((positions[:pivot],positions[pivot:])):
                physical=(pages[z>>2]*4+(z&3)).astype('<u8')
                digests[j].update((physical|np.uint64(q<<32)).tobytes())
                nd[j]+=len(z)
        assert np.count_nonzero(bits)==d[i,21]
        mn=(bits!=0).reshape(pg,4)@np.array([1,2,4,8],dtype='u1')
        assert np.array_equal(mn,np.fromfile(guard(OWN/f'{i}.mask.u8'),'u1'))
        width=np.array([0]+[m.bit_length()-(m&-m).bit_length()+1 for m in range(1,16)])
        records=np.bincount(slots//(4*C),minlength=2)
        for j in range(2):
            y=bits[j*4*C:(j+1)*4*C]
            assert np.bitwise_count(y).sum()==nd[j]
            yield dict(i=i,j=j,records=records[j],pairs=nd[j],distinct=np.count_nonzero(y),
                owners_sha=hashlib.sha256(y).hexdigest(),pairs_sha=digests[j].hexdigest(),
                span_bytes=int(width[mn[j*C:(j+1)*C]].sum())*1024,page_bytes=1024*len(y))
if __name__=='__main__':
    data=list(recover())
    assert len(data)==64 and [sum(t[k] for t in data) for k in ('records','pairs','distinct','page_bytes')]==[80870579,71473003,68008274,31143678*4096]
    w=csv.DictWriter(sys.stdout,fieldnames=data[0],lineterminator='\n')
    w.writeheader();w.writerows(data)
