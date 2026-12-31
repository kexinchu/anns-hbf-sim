"""Independent address and accounting invariants for the T182 handoff. No planner imports."""
from pathlib import Path
import sys, hashlib, json, csv
import numpy as np
D=Path('experiments/E047_h200-comparison')
X=Path('experiments/E050_serial-sharing')
A=Path('build/tier-frontier/ivf')
raw=X/'results'/sys.argv[2]/'raw'
for name in ('ivf-plan-001',sys.argv[2]):
    parent=json.loads((X/f'results/{name}/run.json').read_text())
    assert parent['status']=='completed'
    for path,want in parent['raw_sha256'].items():
        with open(path,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==want
print('verified run hashes')
archive=json.loads((D/'results/ivf-trace-001/raw/inputs.json').read_text())
for path in [A/'30m.p350.w256.n1024.npz',A/'30m.p350.w32.n1024.npz',D/'results/ivf-scan-002/raw/short.npy',Path('build/laion-ivf/scale/data/30m.gt.npy')]:
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==archive[str(path)]
original=np.load(D/'results/ivf-trace-001/raw/traces/ivf_b1.npz')
cold=np.split(original['pages'],original['cuts'][1:-1])[::2]
records=0
for m,w,t in [('ivf',256,256),('fusion',32,96)]:
    base=np.load(A/f'30m.p350.w{w}.n1024.npz')
    c=base['candidates'][:1024,:t]
    assert (base['scanned'][:1024]==t).all()
    for f in sorted((raw/'traces').glob(m+'_*.npz')):
        r=dict(np.load(f))
        b=int(r['B']);level=str(r['level'])
        np.testing.assert_array_equal(r['answers'],base['answers'][:1024])
        paid=r['pre_us']-r['planner_us']
        assert np.all(paid>=0)
        assert np.allclose(paid.reshape(-1,1+t//w)[:,1:],0)
        assert np.all(r['planner_us']>0)
        if level=='L0':
            y=dict(np.load(f.with_name(f.name.replace('L0','L1'))))
            np.testing.assert_allclose(paid,y['pre_us']-y['planner_us'],atol=1e-7)
            for k in ('post_us','answers','hits','useful_bytes','shared_bytes','batch'):
                np.testing.assert_array_equal(r[k],y[k])
            assert int(r['private_bytes'])-int(y['private_bytes'])==4096*(int(r['landing_pages'])-int(y['landing_pages']))
        runs=np.split(r['pages'],r['cuts'][1:-1])
        nr=t//w+1
        for j,o in enumerate(range(0,1024,b)):
            s=slice(o,o+b)
            initial=np.concatenate(cold[s])
            if level=='L1':initial=np.unique(initial)
            assert np.array_equal(initial,runs[j*nr])
            for rank in range(t//w):
                part=c[s,rank*w:(rank+1)*w]//4
                history=c[s,:rank*w]//4
                if level=='L0':
                    want=np.concatenate([np.setdiff1d(x,h) for x,h in zip(part,history)])
                else:
                    want=np.setdiff1d(part,history)
                assert np.array_equal(want,runs[j*nr+1+rank])
        print(f.stem,len(r['pages']),len(runs),'ok')
        records+=1
assert records==56
print('PASS 56 traces. E047 candidate archives and timing-stage invariants reconciled.')
