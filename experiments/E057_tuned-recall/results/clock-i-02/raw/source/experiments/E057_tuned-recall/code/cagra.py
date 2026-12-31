"""Extract private per-query reads from E055 ACE visits. Match GPU tariffs to actual phase widths."""
from record import *
from replay import checked
from cagra_grid import BATCHES,SHAPES
import csv,numpy as np
Q=1024
N=30000000
S=257
src=ROOT/'experiments/E055_recall-h200'
raw=src/'results/cagra-002/raw'
def recover():
    a=np.fromfile(checked(raw/'visits.bin'),'<u4')
    # For each page only the first access by that particular query is charged.
    pos=0
    refs=[[] for _ in range(Q)]
    counts=np.zeros((Q,S),np.int32)
    for t in range(129):
        for q in range(Q):
            for st in (2*t-1,2*t):
                n=int(a[pos]);pos+=1
                if st<0:
                    assert not n
                    continue
                assert n<=(2 if st%2 else 128) and (st or n==128)
                refs[q].append(a[pos:pos+n])
                counts[q,st]=n
                pos+=n
    assert pos==len(a)
    req=np.zeros_like(counts)
    stored=[]
    for q in range(Q):
        phase=np.repeat(np.arange(S),counts[q])
        ids=np.concatenate(refs[q])
        assert ids.max()<N
        odd=phase%2!=0
        assert len(np.unique(ids[~odd]))==np.count_nonzero(~odd)
        pages=np.where(odd,7500000+ids//16,ids//4)
        first=np.sort(np.unique(pages,return_index=True)[1])
        req[q]=np.bincount(phase[first],minlength=S)
        stored.append(pages[first])
    # Single array per stage, already ordered by query. Prefix slices preserve that order.
    idx=np.repeat(np.arange(Q*S),req.ravel())
    phases=idx%S
    seq=np.concatenate(stored)[np.argsort(phases,kind="stable")]
    assert len(seq)==req.sum() and req.sum(1).max()<=16768
    return counts,req,seq
def projected(prices):
    T=67/14.56128
    p={}
    for B in SHAPES:
        row={}
        for k,samples in prices[str(B)].items():
            assert len(samples)==12
            measured=float(np.median(samples[3:]))
            blocks={'clear0':B*32768//256,'finish0':(10*B+63)//64}.get(k,B)
            speed=np.clip(T*24/132*min(blocks,132)/min(blocks,24),1,T)
            charge=min(measured,max(1.,measured/speed))
            if k.startswith('score'):charge=max(charge,1040*B*int(k[5:])/4.8e6)
            if k=='clear0':charge=max(charge,2*B*32768*4/4.8e6)
            row[k]=float(charge)
        p[B]=row
    return p
def generate(out):
    gt=np.load(ROOT/'build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    ans=np.fromfile(checked(raw/'answers.bin'),'<u4').reshape(129,Q,10,2)[:,:,:,0]
    assert np.all(np.diff(np.sort(ans,axis=2).astype('i8'),axis=2)>0)
    hist={int(r['point'][-3:]):int(r['hits']) for r in csv.DictReader((src/'analysis/points.csv').open()) if r['point'].startswith('cagra')}
    assert len(hist)==32
    pricefile=checked(E/'results/gpu-001/raw/price.json')
    p=projected(json.loads(pricefile.read_text()))
    sources={rel(f):sha(f) for f in [raw/'answers.bin',raw/'visits.bin',pricefile,src/'analysis/points.csv',E/'configs/cagra.md']}
    (out/'inputs.json').write_text(json.dumps(dict(prices=p,sources=sources),indent=2))
    counts,req,seq=recover()
    print('L0 pages',len(seq),flush=True)
    for B in BATCHES:
        starts=np.arange(0,Q,B)
        reqB=np.add.reduceat(req,starts,axis=0)
        width=np.maximum.reduceat(counts,starts,axis=0)
        pop=np.minimum(B,Q-starts)
        pre=np.zeros(width.shape)
        post=np.zeros_like(pre)
        # Source is ordered (stage,batch) within each shape.
        ends=np.r_[0,reqB.T.ravel().cumsum()]
        assert ends[-1]==len(seq)
        entry=seq
        bybatch=[]
        for i,k in enumerate(pop):
            cost=p[k]
            pre[i,::2]=cost['vec128']
            pre[i,0]+=cost['clear0']
            pre[i,1::2]=cost['adj2']
            score=np.array([0]+[cost[f'score{x}'] for x in range(8,129,8)])
            post[i,::2]=score[(width[i,::2]+7)//8]
            bybatch.append(np.concatenate([entry[ends[l]:ends[l+1]] for l in range(i,len(ends)-1,len(pop))]))
            assert len(bybatch[-1])==reqB[i].sum()
        for cap,num in sorted(hist.items()):
            point=f'cagra_i{cap:03}'
            hits=(ans[cap,:,:,None]==gt[:,None,:]).any(2).sum(1)
            assert hits.sum()==num
            j=cap*2+1
            reads=reqB[:,:j]
            sizes=reads.sum(1)
            peak=int(reads.max())
            private=2*N*B+2*B*32768*4+int(sizes.max())*4096+64*2**20
            invalid=int(4*N+private+32*peak>7*2**30)
            d=dict(point=point,method='cagra',config=f'ACE64,itopk256,width2,iters={cap}',B=B,recall=num/10240,
                   hits=hits,shared_bytes=4*N,private_bytes=private,invalid=invalid,max_pages=peak,iteration_cap=cap)
            if not invalid:
                idx=np.flatnonzero(reads.ravel())
                assert np.all(reads[:,0]>0)
                last=post[:,:j].copy()
                last[:,-1]+=[p[k]['finish0'] for k in pop]
                first=pre[:,:j].ravel()[idx]
                # Zero-fetch stages pay all work to the preceding phase.
                total=np.add.reduceat((pre[:,:j]+last).ravel(),idx)
                assert (total>=first).all()
                cuts=np.r_[0,reads.ravel()[idx].cumsum()]
                pages=np.concatenate([v[:n] for n,v in zip(sizes,bybatch)])
                assert cuts[-1]==len(pages)==req[:,:j].sum()
                d.update(cuts=cuts,batch=(idx//j).astype('i4'),stage=(idx%j).astype('i4'),pages=pages,pre_us=first,post_us=total-first,
                         answers=ans[cap],useful_bytes=np.add.reduceat(counts[:,:j:2].sum(1)*1024+counts[:,1:j:2].sum(1)*256,starts))
            np.savez(out/f'{point}_b{B}.npz',**d)
        print('batch',B,'done',flush=True)
if __name__=='__main__':generate(Path(sys.argv[-1]))
