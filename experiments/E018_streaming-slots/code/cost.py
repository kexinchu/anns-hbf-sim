"""Calibrate incremental work. Keep E017's first full CQ, score and return in the bill."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import NamedTuple
import numpy as np

R=67/14.56128

def scale(ms,grid):
    speed=np.clip(R*24/132*min(grid,132)/min(grid,24),1,R)
    return min(ms,max(.001,ms/speed))

def write(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def fit(raw,out):
    data=defaultdict(list)
    with (raw/'cost.csv').open() as f:
        for row in csv.DictReader(f):
            r={k:float(v) if k.endswith('_ms') else int(v) for k,v in row.items()}
            data[(r['rep'],r['lo'],r['nominal'],r['mib'])].append(r)
    samples=[]
    for k,a in data.items():
        r=a[0];ns=len(a)
        full=data[(*k[:3],4096)][0]
        assert len(a)==r['chunks'] and sum(x['records'] for x in a)==full['records']
        assert [x['j'] for x in a]==list(range(ns))
        assert sum(x['chunk_pages'] for x in a)==full['pages']
        samples.append(dict(rep=r['rep'],lo=r['lo'],nominal=r['nominal'],b=r['b'],mib=r['mib'],ns=ns,
            prep=r['prep_ms'],prep_device=r['prep_device_ms'],
            hot_ratio=sum(x['hot_ms'] for x in a)/full['hot_ms'],
            cold_ratio=sum(x['score_ms'] for x in a)/full['score_ms'],
            list_ms=median(scale(x['list_ms'],r['lists']) for x in a),
            merge_ms=median(scale(x['merge_ms'],r['b']) for x in a),
            release_ms=median(x['release_ms'] for x in a)))
    keys='prep prep_device hot_ratio cold_ratio list_ms merge_ms release_ms'.split()
    fitted={}
    for b,mib in sorted({(x['b'],x['mib']) for x in samples}):
        rows=[x for x in samples if (x['b'],x['mib'])==(b,mib)]
        fitted[b,mib]=dict(b=b,mib=mib,n=len(rows),**{k:median(x[k] for x in rows) for k in keys})
    write(out/'gpu_fit.csv',list(fitted.values()))
    write(out/'gpu_samples.csv',samples)
    return fitted,data

def verify(raw,data,workloads,datasets,grid):
    with np.load(raw/'answers.npz',allow_pickle=False) as z:
        cases=z['cases'];answers=z['answers'];peak=int(z['peak'])
    assert peak<=7*2**30 and len(cases)==len(data)
    expected=np.load('build/tier30/spann/staged/p35.npz')['answers']
    truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    cursor=0;seen=defaultdict(list);checked=0
    for rep,lo,nominal,b,mib,ns,hits in cases:
        x=answers[cursor:cursor+b]
        cursor+=b
        assert np.array_equal(x,expected[rep*1024+lo:rep*1024+lo+b])
        assert int((x[:,:,None]==truth[lo:lo+b,None,:]).any(-1).sum())==hits
        group='geometric' if nominal in (16,32,64) else 'boundary'
        d=datasets[group]
        ids=np.flatnonzero((d[:,0]==rep)&(d[:,1]==lo)&(d[:,3]==0)&(d[:,22 if d.shape[1]>22 else 2]==nominal))
        assert len(ids)==1
        if mib!=4096:
            records=workloads[group][ids[0],mib].sum(1)
            assert np.array_equal(records,[r['records'] for r in data[rep,lo,nominal,mib]])
            checked+=ns
        if nominal in (48,64):
            seen[nominal,mib].append((rep,lo,b,hits))
    assert cursor==len(answers)
    for n in [48,64]:
        for m in [*grid['chunks_mib'],4096]:
            obs=sorted(seen[n,m])
            assert [(a,b,c) for a,b,c,h in obs]==[(r,i,min(n,1024-i)) for r in (0,1) for i in range(0,1024,n)]
            assert sum(h for a,b,c,h in obs)==19470
    print('GPU calibration cases',len(cases),'ordered answers',cursor,'cross-checked slabs',checked,'peak bytes',peak,flush=True)

class Segment(NamedTuple):
    io:object
    cq:float
    free:float
    busy:float
    tail:float
    lease:int
    records:int
    overhead:float
    extra_list:float
    extra_top:float
    release:float
    extra_core:float

class Batch(NamedTuple):
    row:int
    count:int
    front:float
    prep:float
    pieces:list

def batch(i,d,p,medium,logical,fit,mib,mode):
    b=int(d[i,2]);total=int(d[i,15]);pages=int(d[i,13])
    n=len(medium)
    assert sum(x.n for x in medium)==pages and logical.sum()==total and len(logical)==n
    streaming=mib!=4096
    factor=0 if not streaming or mode=='free' else (2 if mode=='double' else 1)
    # A measured smaller B can be used for a partial tail. No extrapolation of
    # a fictitious higher occupancy: take the nearest larger calibration size.
    ref=min(t for t,m in fit if m==mib and t>=b)
    f=fit[ref,mib]
    prep=f['prep']*factor
    segments=[]
    for j,(s,r) in enumerate(zip(medium,logical)):
        frac=r/total
        # Original distance work scales with the actual records in this slab.
        # Padded tiles cost extra at each boundary, including a short last slab.
        # Use the worse of the paired hot and cold timing ratios, no speed credit.
        base=p[i,3]*frac
        growth=(max(1.,f['hot_ratio'],f['cold_ratio'])-1)*p[i,3]*factor/n if n>1 else 0.
        free=base+growth
        busy=max(free,p[i,4]*frac)
        if mode=='no_hbm':busy=free
        # Keep E017's full CQ cost distributed by pages and its single terminal
        # merge/copy. Extra lists/merges and the credit release are additional.
        extra_list=f['list_ms']*factor if j<n-1 else 0.
        extra_top=f['merge_ms']*factor if j<n-1 else 0.
        release=f['release_ms']*factor
        if mode=='host20':release+=.020
        tail=(p[i,14] if j==n-1 else 0.)+extra_list+extra_top+release
        lease=mib*256 if streaming else s.n
        segments.append(Segment(s,p[i,13]*s.n/pages,free,busy,tail,lease,int(r),
                         extra_list+extra_top+release+growth,extra_list,extra_top,release,growth))
    return Batch(int(i),b,p[i,0]+p[i,1]+prep,prep,segments)
