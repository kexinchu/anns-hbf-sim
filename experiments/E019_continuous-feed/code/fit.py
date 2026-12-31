"""Calibrate dispatch on actual completion permutations. No speed credit for noise."""
from collections import defaultdict
from statistics import median
import csv,sys
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(E.parent/'E018_streaming-slots/code'))
from cost import scale,write

def calibrate(src,out,summary,cfg):
    batches={(int(k),r['i']):r for k,g in summary.items() for r in g['batches']}
    curves=defaultdict(list)
    measurements=defaultdict(list)
    gpu=np.load(src/'answers.npz')
    assert int(gpu['peak'])<=7*2**30
    expected=np.load('build/tier30/spann/staged/p35.npz')['answers']
    gt=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    seen=set();ix=0
    for B,b,rep,lo,i,m,ns,hits in gpu['cases']:
        r=batches[B,i];key=(B,i,m)
        assert (b,rep,lo,hits)==(r['b'],r['rep'],r['lo'],r['hits'])
        assert key not in seen and ns==(r['n']+m*256-1)//(m*256)
        seen.add(key)
        ans=gpu['answers'][ix:ix+b];ix+=b
        assert np.array_equal(ans,expected[1024*rep+lo:1024*rep+lo+b])
        assert (ans[:,:,None]==gt[lo:lo+b,None,:]).any(-1).sum()==hits
    assert ix==len(gpu['answers'])==2*2048*7
    assert seen=={(B,i,m) for B,i in batches for m in [*cfg['grain_MiB'],4096]}
    print('paired CUDA answers',ix,'groups',len(seen),'peak',int(gpu['peak']),flush=True)
    with (src/'dispatch.csv').open() as f:
        for x in csv.DictReader(f):
            t={k:(float(v) if k.endswith('_ms') else int(v)) for k,v in x.items()}
            curves[t['B'],t['row'],t['mib']].append(t)
    assert set(curves)==seen
    samples=[];ratios=defaultdict(list)
    for (B,i,m),a in curves.items():
        r=batches[B,i];b=r['b']
        whole=curves[B,i,4096][0]
        assert [t['j'] for t in a]==list(range(a[0]['chunks']))
        assert sum(t['pages'] for t in a)==r['n'] and sum(t['records'] for t in a)==r['records']
        ratio=[sum(t[k] for t in a)/whole[k] for k in ('hot_ms','score_ms')]
        ratios[B,b,m].append(ratio)
        for t in a:
            host=max(0.,t['wall_ms']-t['stamp_ms']-t['pack_ms']-t['scan_ms'])
            mark=scale(t['stamp_ms'],(t['pages']+255)//256)
            pack=scale(t['pack_ms'],r['lists'])
            scan=scale(t['scan_ms'],1)
            ms=mark+pack+scan+host
            row=dict(B=B,b=b,mib=m,j=t['j'],row=i,host_ms=host,stamp_ms=mark,pack_ms=pack,scan_ms=scan,
                     dispatch_ms=ms,hot_ratio=ratio[0],cold_ratio=ratio[1])
            measurements[B,b,m,t['j']].append(row)
            samples.append(row)
    fit={}
    for key,a in sorted(measurements.items()):
        B,b,m,j=key
        hot,cold=np.median(ratios[B,b,m],axis=0)
        fit[key]=dict(B=B,b=b,mib=m,j=j,n=len(a),growth=max(1.,hot,cold)-1,
            **{k:median(r[k] for r in a) for k in ['dispatch_ms','host_ms','stamp_ms','pack_ms','scan_ms']})
    write(out/'fit.csv',list(fit.values()))
    write(out/'samples.csv',samples)
    return fit
