"""Small archived-input cross-check of the timing and GPU projection interfaces."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import csv,sys
e=Path(__file__).resolve().parent
sys.path.insert(0,str(e/'code'))
import slabs,work,cost,scheduler
prev=e.parent/'E017_accelerator-scaling'
with TemporaryDirectory() as folder:
    f,measure=cost.fit(e/'results/gpu-smoke/raw',Path(folder))
    ref=list(csv.DictReader((prev/'analysis/primary.csv').open()))
    for g,b in [('geometric',64),('boundary',48)]:
        d=np.load(slabs.E16/'results'/slabs.RUNS[g]/'raw/trace.npz')['data']
        p=np.load(prev/'results/ticks-001/raw/projections.npz')[g]
        ii=np.flatnonzero((d[:,3]==0)&(d[:,22 if g=='boundary' else 2]==b))
        ids=ii[np.lexsort((d[ii,1],d[ii,0]))].reshape(2,-1)
        s=slabs.load(e/'results/slabs-001/raw',g)
        s.update(slabs.load(e/'results/whole-001/raw',g))
        work0=work.load(e/'results/work-001/raw',g)
        for mib in (4096,128,1024,2048):
            groups=[[cost.batch(i,d,p,s[i,mib],work0[i,mib].sum(1) if mib!=4096 else work0[i,128].sum(keepdims=True).ravel(),f,mib,'main') for i in ix] for ix in ids]
            for w in [1,2,3]:
                slots=2 if mib!=4096 else w
                cap=(mib*256 if mib!=4096 else int(d[ids,13].max()))*slots
                metrics,t=scheduler.evaluate(groups,ids,d,p,w,cap)
                if mib==4096:
                    old=next(x for x in ref if x['group']==g and int(x['b'])==b and int(x['w'])==w and x['method']!='early')
                    assert abs(metrics['qps']/float(old['qps'])-1)<.002
                assert metrics['peak_used_mib']<=cap/256
                print(g,b,mib,w,'PASS',len(t),'slab traces')
