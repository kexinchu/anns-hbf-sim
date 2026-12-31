"""T172. Rebatch immutable E046 selections, preserving list and query identity."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
from record import E,sha
ROOT=E.parents[1]
U=ROOT/'experiments/E046_motivation-sg3'
T=ROOT/'experiments/laion-ivf-rabitq/tier-frontier'
POST=ROOT/'build/tier30/spann'
RUM=ROOT/'build/tier-frontier/rummy'
Q=ROOT/'build/laion-ivf/graph-v1/query.npy'
GT=ROOT/'build/laion-ivf/scale/data/30m.gt.npy'
RR=U/'results/rummyroute-001/raw/route.npz'
RA=U/'results/actual-rummy-002/raw/p300.npz'
SD=POST/'directory.npz'
SA=POST/'staged/p35.npz'
SI=POST/'posting_ids.i32'
RBS=[1,4,8,16,32,64,128,256,512]
SBS=[1,2,4,8,16,24,32,48,64,96,128,256]
N=1024
def signature(a):return hashlib.sha256(a.tobytes()).hexdigest()
def inputs():
    q=np.load(Q,mmap_mode='r')[:N];gt=np.load(GT,mmap_mode='r')[256:1280]
    assert signature(q)=='cbd05e552a87abbca24c724a1acb84d5595d83b5c4afca688c648d967779f05b'
    assert signature(gt)=='e5892f7430bd2faeb52c1b38b36b6899739d012e6964efd9117001b354c0ca16'
    return q,gt
def hits(ans,gt):
    assert ans.shape==gt.shape==(N,10) and (np.diff(np.sort(ans),axis=1)>0).all()
    return (ans[:,:,None]==gt[:,None,:]).any(1).sum(1)
def batches(method,B):
    return [(i,min(i+B,N)) for i in range(0,N,B)]
def group_cuts(count):
    off=np.r_[0,np.cumsum(count,dtype='i8')]
    c=[0];x=0
    while x<len(count):
        hi=int(np.searchsorted(off,off[x]+8192,side='right'))-1
        assert hi>x;x=hi;c.append(hi)
    return np.asarray(c,'i4')
def get(method):
    _,gt=inputs()
    if method=='spann':
        with np.load(SA) as z,np.load(SD) as d:
            heads=z['selected_heads'][:N];active=z['active'][:N];answers=z['answers'][:N]
            off=d['offsets'];lengths=d['counts'];records=d['record_offsets']
            assert np.array_equal(np.diff(off),(lengths*1028+4095)//4096)
        return heads,active,answers,off[:-1],np.diff(off),lengths,records
    with np.load(RR) as z,np.load(RA) as a:
        heads=z['p300'].astype('i4');lengths=z['lens'];starts=z['starts'];answers=a['answers']
        assert np.array_equal((heads[:,:,None]==z['truth_lists'][:,None,:]).any(1).sum(1),hits(answers,gt))
    return heads,np.ones_like(heads,dtype=bool),answers,starts,(lengths+3)//4,lengths,None
def layout(out,method):
    q,gt=inputs()
    heads,active,answers,starts,npage,lengths,records=get(method)
    truth=hits(answers,gt)
    assert truth.sum()==(9735 if method=='spann' else 9745)
    is_sp=method=='spann'
    if is_sp:ids=np.memmap(SI,mode='r',dtype='<i4')
    for B in (SBS if is_sp else RBS):
        spans=[];nc=[];nsc=[];bi=[];useful=[];scores=[];entries=[];qsz=[]
        for j,(lo,hi) in enumerate(batches(method,B)):
            sub=heads[lo:hi][active[lo:hi]]
            h,num=np.unique(sub,return_counts=True)
            assert len(h)
            size=npage[h];individual=np.vstack((starts[h],size)).T.astype('u4')
            spans.append(individual);cuts=np.array([0,len(h)],'i4') if is_sp else group_cuts(size)
            nc.extend(np.add.reduceat(size,cuts[:-1]).tolist())
            nsc.extend(np.diff(cuts));bi.extend([j]*(len(cuts)-1));qsz.append(hi-lo)
            scores.extend(np.add.reduceat(lengths[h]*num,cuts[:-1]).tolist())
            entries.append(len(h))
            if is_sp:
                pool=np.concatenate([ids[records[k]:records[k+1]] for k in h]);pool.sort()
                distinct=1+np.count_nonzero(pool[1:]!=pool[:-1]);assert 0<=pool[0]<=pool[-1]<30000000
            else:distinct=lengths[h].sum()
            useful.append(int(distinct)*1024)
        chunks=np.r_[0,np.cumsum(nsc,dtype='i8')]
        pages=np.r_[0,np.cumsum(nc,dtype='i8')]
        bidx=np.asarray(bi,'i4')
        span=np.concatenate(spans)
        assert len(span)==chunks[-1] and np.all(span[:,1]>0)
        assert np.array_equal(np.add.reduceat(span[:,1],chunks[:-1]),np.diff(pages))
        assert np.all(np.bincount(bidx,weights=nc)*4096>=useful)
        assert is_sp or max(nc)<=8192
        if B==4:
            orig=U/('results/spann-001/raw/traces/spann_p035_r0.npz' if is_sp else 'results/rummy-est-001/raw/traces/rummy_p300_r0.npz')
            with np.load(orig) as z:
                assert np.array_equal(z['cuts'],pages) and np.array_equal(z['batch'],bidx)
                assert np.array_equal(z['useful_bytes'],useful)
                p=z['pages'];off=np.r_[0,np.cumsum(span[:,1],dtype='i8')]
                for i in range(0,len(span),8192):
                    v=span[i:i+8192];k=i+len(v)
                    assert np.array_equal(p[off[i]:off[k]],np.arange(off[i],off[k])+np.repeat(v[:,0].astype('i8')-off[i:k],v[:,1]))
        path=out/f'{method}_b{B}.npz'
        with path.open('xb') as f:np.savez(f,method=method,B=B,spans=span,cuts=pages,batch=bidx,
          useful_bytes=np.asarray(useful,'i8'),recall=truth.sum()/10240,hits_q=truth,
          scored_n=np.asarray(scores,'i8'),list_cuts=chunks,batch_size=np.asarray(qsz,'i4'),
          unique_lists=np.asarray(entries,'i4'),answer_sha=signature(answers))
        print(method,B,len(bi),pages[-1],max(nc),int(sum(useful)/1024),truth.sum(),flush=True)
if __name__=='__main__':
    out=Path(sys.argv[1]);d=out/'layout';d.mkdir()
    layout(d,'rummy');layout(d,'spann')
    (out/'sources.json').write_text(json.dumps({str(p):sha(p) for p in [RR,RA,SD,SA,SI,Q,GT,T/'rummy_scan.cu',T/'spann30_query.cu',T/'spann30_query.py',T/'rummy_frontier.py']},indent=2))
