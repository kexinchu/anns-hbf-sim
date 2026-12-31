"""Generate complete GPU SQs from the frozen rank and directory and profile per-group costs."""
import sys, hashlib
import numpy as np
import cupy as cp
from common import *
sys.path.insert(0,str(G/'gpu'))
from device import Front,blocks,ACTIVE,H
from reference import directory
U=np.uint32

def main(out):
    assert __debug__
    big=BIG/out.parent.name;big.mkdir(parents=True)
    fixture=G/'gpu/device-001/production.npz'
    sig=json.loads(pinned(G/'results/order-gpu-001','checks.json').read_text())
    assert sha(fixture)==sig['input_sha']
    f=Front(cp,fixture,external_slots=True)
    rank=np.load(fixture)
    module=cp.RawModule(code=(E/'code/device.cu').read_text(),options=('-std=c++17',))
    emit,bell,validate=[module.get_function(n) for n in ('emit','bell','validate')]
    for fn in (emit,bell,validate):fn.compile()
    sq=cp.empty((TOTAL,4),'u4');cq=cp.empty_like(sq)
    door=cp.empty((TOTAL//256,2),'u4')
    landed=cp.zeros(TOTAL,'u4')
    pp={c:plans(c) for c in FIXED}
    checks={};costs=[];stream=cp.cuda.Stream(non_blocking=True)
    files=[fixture,G/'gpu/device.py',G/'gpu/reference.py',ROOT/'src/gpu_ftl.cu',ROOT/'src/gpu_ftl.hpp']
    put(out/'inputs.json',{str(p):sha(p) for p in files})
    for c in FIXED:
        (big/f'k{c}').mkdir()
        save(out/f'plan{c}.csv',pp[c])
    for r in (0,1):
        old=np.memmap(source(r),dtype='<u4',mode='r').reshape(-1,4)
        fp={c:(big/f'k{c}/commands{r}.bin').open('xb') for c in FIXED}
        paircount=0
        with stream:
            for b in range(16):
                idx=r*16+b
                src,owner,_,pairs=directory(rank['rank'][idx],rank['start'],rank['sizes'])
                paircount+=pairs
                f.owner.fill(0)
                f.launch('mark',blocks(64*93),f.rank[idx],f.owner,f.err)
                f.launch('count_heads',blocks(2*H),f.owner,f.sizes,f.local,f.blocks)
                f.launch('sum_heads',1,f.blocks,f.summary,f.err,threads=1024)
                f.launch('compact',blocks(2*H),f.owner,f.start,f.sizes,f.local,f.blocks,f.src,f.err)
                np.testing.assert_array_equal(f.owner.get(),owner)
                np.testing.assert_array_equal(f.src[:len(src)].get(),src)
                n=int(src[:,1].sum())
                assert int(f.summary.get()[1])==n
                order=FIXED[b%len(FIXED):]+FIXED[:b%len(FIXED)]
                for c in (order[::-1] if r else order):
                    grain=TOTAL//c
                    groups=[x for x in pp[c] if x['batch']==b]
                    assert sum(a['pages'] for a in groups)==n
                    start=groups[0]['offset']
                    def launch():
                        emit((blocks(ACTIVE*32),),(256,),(f.src,f.summary,sq,U(groups[0]['epoch']),U(c),U(grain),f.err))
                    launch()
                    sample=sq[:n].get();ref=old[start:start+n]
                    np.testing.assert_array_equal(sample[:,[0,2]],ref[:,[0,2]])
                    sim=np.zeros((n,4),'u4')
                    for a in groups:
                        t=a['within'];j=a['pages'];v=sample[t:t+j]
                        np.testing.assert_array_equal(v[:,1],np.arange(j)+a['dest'])
                        assert (v[:,3]==a['epoch']).all()
                        sim[t:t+j,0]=np.arange(j-1,-1,-1)
                        sim[t:t+j,1]=sim[t:t+j,0]+a['dest']
                        sim[t:t+j,2]=a['epoch']
                    sample.tofile(fp[c])
                    cq[:n].set(sim)
                    def publish(a):
                        t=a['within'];n=a['pages']
                        bell((blocks((n+255)//256),),(256,),(sq[t:],U(n),U(a['epoch']),door,f.err))
                    def drain(a):
                        t=a['within'];n=a['pages']
                        validate((blocks(n),),(256,),(sq[t:],cq[t:],landed,U(n),U(a['dest']),U(a['epoch']),f.err))
                    for a in groups:
                        publish(a)
                        y=door[:(a['pages']+255)//256].get()
                        assert (y[:,1]==a['epoch']).all()
                        np.testing.assert_array_equal(y[:,0],np.minimum(a['pages'],256*np.arange(1,len(y)+1)))
                    marks=cp.zeros((1+2*len(groups),2),'u8')
                    def mark(v):f.launch('clock_mark',1,marks,U(v),threads=1)
                    stream.synchronize()
                    stream.begin_capture()
                    mark(0);launch();mark(1)
                    for k,a in enumerate(groups):
                        mark(4*k+2);publish(a);mark(4*k+3)
                        mark(4*k+4);drain(a);mark(4*k+5)
                    graph=stream.end_capture()
                    for t in range(-1,6):
                        landed.fill(0);graph.launch(stream);stream.synchronize()
                        assert int(f.err.get()[0])==0
                        m=marks.get().astype('i8')
                        z=m[:,1]-m[:,0]
                        assert min(z)>0
                        for k,a in enumerate(groups):
                            costs.append(dict(slots=c,rep=r,batch=b,group=k,pages=a['pages'],trial=t,
                                              emit_ns=z[0] if k==0 else 0,bell_ns=z[1+2*k],cq_ns=z[2+2*k]))
                    for a in groups[-c:]:
                        assert (landed[a['dest']:a['dest']+a['pages']].get()==a['epoch']).all()
                    del graph,marks
                print('validated',r,b,n,flush=True)
        assert paircount==49_491_635
        for c in FIXED:
            path=Path(fp[c].name)
            fp[c].close()
            assert path.stat().st_size==N*16
            checks[str(path)]=sha(path)
    for c in FIXED:assert len({checks[str(big/f'k{c}/commands{r}.bin')] for r in [0,1]})==1
    free,total=cp.cuda.runtime.memGetInfo();assert total-free<7*2**30
    save(out/'cost.csv',costs)
    put(out/'checks.json',dict(sq=checks,cupy=cp.__version__,cuda=cp.cuda.runtime.runtimeGetVersion(),bytes_used=total-free,pairs_per_pass=paircount))
if __name__=='__main__':main(Path(sys.argv[1]))
