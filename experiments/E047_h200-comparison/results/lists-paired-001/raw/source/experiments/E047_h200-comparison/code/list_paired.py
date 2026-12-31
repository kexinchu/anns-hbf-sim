"""Paired physical-P-core control. Two series x three interleaved repetitions.
Metadata and posting-page fixture are shared off-clock; no timed work is reused.
"""
from list_common import *
import list_boundary as P
import list_spann as S
import os
def io_init():os.sched_setaffinity(0,{6,7})
def paired(B,j,lo,hi,plan,unique,dest,v):
    assert os.sched_getaffinity(0)=={4}
    q=S.q[lo:hi];s=S.s
    def route():
        r,dev=S.route(q)
        return [r['route_ms']*1e3,*dev],np.any(r['rank']!=S.heads[lo:hi],axis=1).sum()
    def score():
        dev=S.costs(plan,unique,dest);ids,ms=s.score(plan,unique,dest)
        np.testing.assert_array_equal(ids,S.answers[lo:hi])
        return [ms*1000,*dev],ids
    for _ in range(2):route();score()
    for rep in range(2):
        for k in range(3):
            if (k+rep+j)%2:r,dr=route();sc,ids=score()
            else:sc,ids=score();r,dr=route()
            v['paired_route'][j,rep,k]=r;v['paired_score'][j,rep,k]=sc;v['paired_drift'][j,rep,k]=dr
    v['answers'][lo:hi]=ids
    v['route'][j]=np.median(v['paired_route'][j],axis=(0,1))
    v['scores'][j]=np.median(v['paired_score'][j],axis=(0,1))
    v['directions'][j]=np.median(v['paired_drift'][j])
if __name__=='__main__':
    os.sched_setaffinity(0,{4});out=Path(sys.argv[1]);S.begin=ns()
    P.widths=S.SBS=[48,64,72,80,84,96,128,160]
    def lookup(method,B):
        if B in (72,80,84,160):
            with np.load(E/f'results/lists-boundary-001/raw/layout/spann_b{B}.npz') as z:return dict(z)
        return source(method,B)
    S.source=lookup;S.out=out;(out/'traces').mkdir()
    print('CPU',os.sched_getaffinity(0),'I/O pool {6,7} paired reps 2x3',flush=True)
    S.initialize();res=S.prepare()
    for B,(z,v,_,_) in res.items():
        n=len(z['batch']);v['paired_route']=np.zeros((n,2,3,4));v['paired_score']=np.zeros((n,2,3,5));v['paired_drift']=np.zeros((n,2,3),'i4')
    P.score(res,paired,io_init);S.finish(res)
    for i in range(2):
        S.out=out/f'repeat{i+1}';(S.out/'traces').mkdir(parents=True)
        for B,(z,v,_,_) in res.items():
            v['route']=np.median(v['paired_route'][:,i],axis=1)
            v['scores']=np.median(v['paired_score'][:,i],axis=1)
        S.finish(res)
