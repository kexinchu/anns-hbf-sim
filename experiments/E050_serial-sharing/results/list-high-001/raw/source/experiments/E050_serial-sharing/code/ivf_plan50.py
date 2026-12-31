"""E050 paired on-device planning and validation for the two IVF variants."""
from pathlib import Path
import sys, csv, json
import numpy as np
from time import perf_counter_ns as tick
ROOT=Path(__file__).resolve().parents[3]
P=ROOT/'experiments/E047_h200-comparison'
sys.path.insert(0,str(P/'code'))
from ivf_trace import ARCH, HOT, RAW, N, table, recover, BATCHES
SIZES=sorted(BATCHES+[96,112,120])
LEVELS=['L0','L1']
PRICES=[(512,-1,'cold'),(256,0,'plan256r0'),(32,0,'plan32r0'),(32,1,'plan32r1'),(32,2,'plan32r2')]
def inputs(out):
    arch=dict(np.load(ARCH/'30m.p350.w256.n1024.npz'))
    cold,short=recover(out,P/'results/ivf-scan-002/raw',arch)
    bad=[int(r['query']) for r in csv.DictReader((out/'singleton-recovery.csv').open())]
    assert bad==[450,471,639,952]
    # Keep page identities separate from row IDs. A negative value only binds a page.
    a=short.copy()
    for i in bad:
        a[i]=-1
        a[i,:len(cold[i])]=-cold[i].astype('i8')-2
    return a,arch['candidates'][:N].astype('i8'),bad
class Plan:
    def __init__(self,b,module,cp):
        self.b=b
        self.directory=cp.empty(b*512,'u8')
        self.pages=cp.empty(b*512,'i4')
        self.cuts=cp.zeros(5,'i4')
        self.slots=cp.empty(b*512,'i4')
        self.keys=cp.empty(b*512,'u8')
        self.head=cp.empty(b*512,'i4')
        self.gen,self.flags,self.bind=(module.get_function(k) for k in ('make_keys','heads','bind_keys'))
        self.cp=cp
    def run(self,ids,width,phase,private):
        n=self.b*width
        grid=((n+127)//128,)
        block=(128,)
        keys=self.keys[:n]
        self.gen(grid,block,(ids,np.int32(self.b),np.int32(width),np.int32(phase),np.int32(private),self.directory,self.cuts,keys,self.slots))
        keys.sort()
        self.flags(grid,block,(keys,self.head,np.int32(n)))
        rank=self.cp.cumsum(self.head[:n],dtype=self.cp.int32)
        self.bind(grid,block,(ids,np.int32(width),np.int32(phase),keys,rank,np.int32(n),self.cuts,self.directory,self.pages,self.slots))
    def check(self,ids,width,phase,private,seen):
        cold=phase<0
        rows=8 if cold else 4
        a=ids.ravel() if cold else ids[:,phase*width:(phase+1)*width].ravel()
        addr=a < -1
        ok=addr|(a>=HOT) if cold else a>=0
        tags=np.where(addr,-a-2,a//rows+(RAW if cold else 0))
        tags+=((np.arange(len(a))//width)*private)<<24
        fresh=np.setdiff1d(np.unique(tags[ok]),seen,assume_unique=True)
        combined=np.concatenate((seen,fresh))
        j=max(0,phase)
        assert np.array_equal(self.cuts[j:j+2].get(),[len(seen),len(combined)])
        assert np.array_equal(self.directory[:len(combined)].get(),combined)
        gpu=self.pages[:len(combined)].get()
        assert np.array_equal(gpu,combined&0xffffff)
        slots=self.slots[:len(a)].get()
        assert (slots[~ok]==-1).all()
        assert (slots[addr]<-1).all()
        assert (slots[ok&~addr]>=0).all()
        loc=np.where(addr,-slots-2,slots//rows)
        assert np.array_equal(combined[loc[ok]],tags[ok])
        assert np.array_equal(slots[ok&~addr]%rows,a[ok&~addr]%rows)
        return combined,gpu[len(seen):].astype('u4')
def main(raw,mode):
    import cupy as cp
    sync=cp.cuda.runtime.deviceSynchronize
    code=cp.RawModule(code=Path(__file__).with_suffix('.cu').read_text())
    a,c,bad=inputs(raw)
    print('CUDA',cp.__version__,cp.cuda.runtime.runtimeGetVersion(),flush=True)
    if mode=='check':
        folder=raw/'logical';folder.mkdir()
        ac=cp.asarray(a);cc=cp.asarray(c)
        for b in SIZES:
            for level in LEVELS:
                private=int(level=='L0')
                emitted={'ivf':[],'fusion':[]}
                plans={}
                for start in range(0,N,b):
                    n=min(b,N-start)
                    if n not in plans: plans[n]=Plan(n,code,cp)
                    plan=plans[n];sl=slice(start,start+n)
                    for width,phase,tag in PRICES:
                        if phase<=0:seen=np.empty(0,'i8')
                        plan.run((ac if phase<0 else cc)[sl],width,phase,private)
                        seen,pages=plan.check((a if phase<0 else c)[sl],width,phase,private,seen)
                        if phase<0 or width==256:emitted['ivf'].append(pages)
                        if phase<0 or width==32:emitted['fusion'].append(pages)
                for m,rr in emitted.items():
                    cuts=np.r_[0,np.cumsum([len(x) for x in rr],dtype='i8')]
                    assert np.diff(cuts).min()>0
                    np.savez(folder/f'{m}_b{b}_{level}.npz',pages=np.concatenate(rr),cuts=cuts)
                print('verified',b,level,'pages',*(sum(map(len,rr)) for rr in emitted.values()),flush=True)
        return
    prof=mode=='profile'
    assert prof or mode=='plain'
    samples=[]
    for b in [x for x in SIZES if x<=256]:
        # Exclude the four page-only historical rows from timing on both levels.
        starts=[s for s in range(0,N-b+1,b) if not any(s<=i<s+b for i in bad)]
        starts=[starts[i] for i in np.linspace(0,len(starts)-1,min(5,len(starts)),dtype=int)]
        assert starts
        works=[Plan(b,code,cp) for _ in LEVELS]
        for si,s in enumerate(starts):
            sl=slice(s,s+b)
            ac,cc=cp.asarray(a[sl]),cp.asarray(c[sl])
            for width,phase,stage in PRICES:
                ids=ac if phase<0 else cc
                for k,w in enumerate(works):
                    for _ in range(3):w.run(ids,width,phase,1-k)
                sync()
                for rep in range(4 if prof else 12):
                    order=(1,0) if (si+rep)%2 else (0,1)
                    for k in order:
                        w=works[k];tag=LEVELS[k]+'_'+stage
                        if prof:cp.cuda.nvtx.RangePush(f'ivf.{b}.{tag}.{s}')
                        t=tick()
                        w.run(ids,width,phase,1-k)
                        sync()
                        elapsed=(tick()-t)/1000
                        if prof:cp.cuda.nvtx.RangePop()
                        samples.append(dict(B=b,stage=tag,start=s,rep=rep,wall_us=elapsed))
        print(mode,b,starts,len(samples),flush=True)
    table(raw/'samples.csv',samples)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
