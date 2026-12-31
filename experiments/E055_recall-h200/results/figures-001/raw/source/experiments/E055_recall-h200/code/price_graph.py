"""Match wave shapes from the real 30M traversal to local device-kernel service times."""
from record import *
import numpy as np
out=Path(sys.argv[2])
def verified(path):
    run=path.parent.parent
    meta=json.loads((run/'run.json').read_text())
    assert meta['status']=='completed' and sha(path)==meta['raw_sha256'][rel(path)]
    return path
R=E/'results'
a,b=[json.loads(verified(R/d/'raw/price.json').read_text()) for d in ['gpu-001','gpu-002']]
prices={k:a[k]+b[k] for k in a}
prices.update(json.loads(verified(R/'gpu-002/raw/finish.json').read_text()))
costs={k:np.median(v).item() for k,v in prices.items()}
(out/'medians.json').write_text(json.dumps(costs,indent=2))
def prices_for(q,parameter):
    maxima=q.max(2)
    is_adj=np.broadcast_to(np.arange(maxima.shape[1])%2==1,maxima.shape)
    assert maxima[:,1::2].max()<=2 and maxima[:,::2].max()<=128
    # All CUDA kernels launch one to four blocks. E047 small grid projection=1x.
    price={k:np.quantile(v,parameter) for k,v in prices.items()}
    score=np.array([0]+[price[f'score{m}'] for m in range(8,129,8)])
    # All 64 children per selected graph parent are inspected before visited filtering.
    pre=np.where(is_adj,price['adj2'],price['vec128'])*1.
    pre[:,0]+=price['clear0']
    post=np.where(is_adj,0.,score[(maxima+7)//8])
    post[:,-1]+=price['finish']
    return pre,post
for f in sorted((R/sys.argv[1]/'raw').glob('cagra_i*.npz')):
    with np.load(verified(f)) as d:
        q=d['by_query']; cap=int(d['iteration_cap']); st=d['stage'];bch=d['batch']
        assert q.shape==(256,1+cap*2,4) and np.all(q[:,0]==128)
        active=bch.astype(np.int64)*q.shape[1]+st
        assert np.all(np.diff(active)>0)
        assert np.array_equal(np.unique(bch[st==0]),np.arange(256))
        pre,post=prices_for(q,.5)
        # Bill any cache-hit-only phases (no real read) to the preceding
        # wave's completion. No prefetch or service overlap.
        first=pre.ravel()[active]
        last=np.add.reduceat((pre+post).ravel(),active)-first
        assert np.all(last>=-1e-8) and abs(first.sum()+last.sum()-pre.sum()-post.sum())<1e-5
        lo,hi=[sum(x.sum() for x in prices_for(q,k)) for k in (0.,1.)]
        data={k:d[k] for k in ('method','config','recall','cuts','batch','private_bytes','shared_bytes','iteration_cap','hits')}
        np.savez(out/f.name,**data,pre_us=first,post_us=np.maximum(last,0.),source_trace=rel(f),source_sha=sha(f),
                 app_min_us=lo,app_max_us=hi,price_files=['gpu-001','gpu-002'])
        print(f.stem,d['hits'].sum(),d['cuts'][-1],first.sum()+last.sum(),flush=True)
assert len(list(out.glob('cagra_i*.npz')))==(14 if sys.argv[1]=='cagra-003' else 18)
