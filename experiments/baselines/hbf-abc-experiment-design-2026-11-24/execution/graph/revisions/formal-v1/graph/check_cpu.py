"""Independent numerical/path checks. Fixtures are unit checks, not LAION evidence."""
import argparse,json,time
import numpy as np
from assets import Assets
from engine import Engine


def drive(engine,q,org):
    gen=engine.query(q,org);trace=[]
    try:
        r=next(gen)
        while True:
            trace.append((r.kind,r.ids.copy(),r.reason))
            r=gen.send(engine.a.fetch(r.kind,r.ids))
    except StopIteration as done:return done.value,trace


class Fixture:
    def __init__(self):
        rng=np.random.default_rng(13);self.n=32;self.d=4;self.degree=3;self.entry=0
        self.codes=rng.integers(0,32,(self.n,self.d),dtype=np.uint8)
        self.centroid=np.array([.25,-.5,1,2],np.float32)
        self.pivots=np.repeat(np.arange(256,dtype=np.float32)[:,None],self.d,axis=1)
        self.raw=self.codes.astype(np.float32)+self.centroid
        self.chunks=np.arange(self.d+1,dtype=np.int32)
        self.labels=np.arange(self.n,dtype=np.uint32)//8;self.order=np.arange(self.n,dtype=np.int64)
        self.offsets=np.arange(0,self.n+1,8,dtype=np.int64)
        self.centers=self.raw.reshape(4,8,4).mean(axis=1)
        self.router_graph=np.array([[j for j in range(4) if j!=i] for i in range(4)],np.int32)
        self.adjacency=np.array([[3,(i+1)%self.n,(i+7)%self.n,(i+13)%self.n] for i in range(self.n)],np.uint32)
    def fetch(self,kind,ids):
        if kind=='region':return self.codes[ids].copy(),self.adjacency[ids].copy()
        return {'codes':self.codes,'adj':self.adjacency,'raw':self.raw}[kind][ids].copy()


def independent_c_path(a,q,beam):
    # Pure Python scalar scores and list sort, no shared LUT/top/frontier code.
    distance=lambda i:sum((float(a.raw[i,d])-float(q[d]))**2 for d in range(a.d))
    frontier=[a.entry];seen={a.entry};expanded=set();path=[]
    while True:
        selected=next((i for i in frontier if i not in expanded),None)
        if selected is None:break
        expanded.add(selected);path.append(selected)
        for j in a.adjacency[selected,1:1+int(a.adjacency[selected,0])]:
            j=int(j)
            if j not in seen:seen.add(j);frontier.append(j)
        frontier=sorted(frontier,key=lambda i:(distance(i),i))[:beam]
    return path,frontier


def unit_checks():
    a=Fixture();q=np.array([4.1,11.4,17.7,5.9],np.float32)
    exact=np.argsort(np.sum((a.raw.astype(np.float64)-q)**2,axis=1),kind='stable')[:10]
    checks={}
    for org in 'ABC':
        e=Engine(a,'cpu',beam=a.n,width=3,rerank=a.n,probes=4,local_steps=4)
        result,tr=drive(e,q,org);assert np.array_equal(result['ids'],exact),(org,result['ids'],exact)
        checks[org+'_complete_reachable_exact']=True
    e=Engine(a,'cpu',beam=12,width=1,rerank=12)
    result,tr=drive(e,q,'C');path=[int(x) for k,ids,r in tr if k=='adj' for x in ids]
    independent,frontier=independent_c_path(a,q,12)
    assert path==independent,(path,independent)
    checks['C_limited_beam_independent_python_path']=True
    for steps in [1,8]:
        e=Engine(a,'cpu',beam=a.n,width=1,rerank=a.n,local_steps=steps)
        result,tr=drive(e,q,'B');assert result['expanded']==a.n
        assert np.array_equal(result['ids'],exact)
    checks['B_all_edges_retained_across_local_step_choices']=True
    return checks


def real_checks(root,out,query=0):
    a=Assets(root);e=Engine(a,'cpu',beam=768,width=4,rerank=128)
    q=np.asarray(a.queries[query]).copy();ids=np.array([0,1,77,1011,400000,a.n-1],np.int64)
    lut=e.lut(q);scores=e.score(lut,a.codes[ids]);recon=np.empty((len(ids),a.d),np.float64)
    # Independently reconstruct quantized vectors from original pivot table.
    for m,(lo,hi) in enumerate(zip(a.chunks[:-1],a.chunks[1:])):
        for r,i in enumerate(ids):recon[r,lo:hi]=a.pivots[int(a.codes[i,m]),lo:hi].astype(np.float64)+a.centroid[lo:hi]
    reference=np.sum((recon-q.astype(np.float64))**2,axis=1)
    assert np.allclose(scores,reference,rtol=2e-6,atol=2e-6)
    start=time.perf_counter();answer,trace=drive(e,q,'C')
    np.save(str(out)+'-ids.npy',answer['ids']);np.save(str(out)+'-dist.npy',answer['distances'])
    np.savez_compressed(str(out)+'-requests.npz',**{f'{j}_{k}':ii for j,(k,ii,_) in enumerate(trace)})
    stats=dict(real_dataset='LAION10M',query=query,org='C',beam=768,width=4,rerank=128,
        independent_reconstructed_PQ_max_absolute_error=float(np.max(np.abs(scores-reference))),
        CPU_search_seconds=time.perf_counter()-start,expanded=answer['expanded'],reads=len(trace),
        scope='CPU actual full-corpus index closed-loop correctness reference; not GPU/HBF performance')
    from pathlib import Path
    Path(str(out)+'.json').write_text(json.dumps(stats,indent=2));return stats


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--real-root');p.add_argument('--out');p.add_argument('--query',type=int,default=0);a=p.parse_args()
    print(json.dumps(unit_checks()))
    if a.real_root:print(json.dumps(real_checks(a.real_root,a.out,a.query)))
