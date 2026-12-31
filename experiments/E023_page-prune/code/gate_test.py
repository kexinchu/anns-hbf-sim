"""T064 static trace regression and causality/occupancy checks in temporary storage."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gate import call, compile_engine, GRAIN


def synthetic(engine):
    # Exactly one reaction delay after the first GPU release. The second
    # submission must see this barrier even with zero decision overhead.
    m=np.array([[7,1,1,0,0.1,1,0.04,0.,0.,0.]])
    w=np.tile(np.array([.001,.005,.002,0.,.005,0.]),(2,1))
    args=(np.array([123,567],'i4'),np.array([5,9],'i4'),np.array([1,4],'u1'))
    for cost in (0,.04):
        m[0,6]=cost
        x,s=call(engine,m,w,*args)
        for j in range(2):
            l=int(args[2][j])
            assert abs(x[j,6]-x[j,26]-(60000000+17024*l)/3e9)<1e-12
        assert abs(x[1,26]-x[0,10]-cost)<1e-12
        assert s[6]==GRAIN
    m[0,5:7]=0
    x,s=call(engine,m,w,*args)
    assert x[1,26]==x[0,26] and s[6]==2*GRAIN
    # A gated batch cannot block an already published B0 slab. B1 then
    # occupies A0's released slot while A1's decision is still executing.
    m=np.array([[7,1,1,0,.001,1,.1,0.,0.,0.],[11,1,1,2,.001,0,0,0,0,2]])
    w=np.tile(w,(2,1))
    args=(np.array([10,11,12,13],'i4'),np.array([1,2,3,4],'i4'),np.ones(4,'u1'))
    x,s=call(engine,m,w,*args)
    a0,a1=x[x[:,0]==7]
    b0,b1=x[x[:,0]==11]
    assert b0[26]<a0[10] and b1[26]==a0[10]<a1[4]<=a1[26]
    assert b1[6]<a1[4] and b0[7]>=a1[4]
    # Second slab finishes HBF first. GPU still consumes the two slabs in order.
    m=np.array([[7,50,1,0,.1,0,0,0,0,0]])
    x,s=call(engine,m,w[:2],np.r_[np.arange(50)*20000,5].astype('i4'),
             np.ones(51,'i4'),np.ones(51,'u1'))
    assert x[1,6]<x[0,6] and x[1,7]>=x[0,10]
    # Slabs smaller than the old grain and mixed gating under real backpressure.
    rng=np.random.default_rng(23)
    for k in range(12):
        sizes=rng.integers(1,38000,size=(5,2))
        ff=rng.integers(0,2,5)
        off=np.r_[0,sizes.sum(axis=1).cumsum()[:-1]]
        m=np.column_stack([np.arange(5),sizes,off,rng.random(5)*.02,ff,
                           ff*rng.random(5)*.05,np.zeros((5,2)),np.arange(5)*2])
        w=rng.random((10,6))*.03
        w[:,4]=w[:,1]*1.8
        n=sizes.sum()
        pages=rng.integers(0,7_500_000,size=n,dtype='i4')
        refs=rng.integers(1,17,size=n,dtype='i4')
        lanes=rng.integers(1,5,size=n,dtype='u1')
        x,s=call(engine,m,w,pages,refs,lanes)
        assert s[6]==2*GRAIN and np.any(x[:,12]>0)
    print('PASS synthetic gated, zero-cost, ungated, first-release refill, overtaking, 12 random trials',flush=True)


def archived(engine):
    root=Path(__file__).resolve().parents[2]
    folder=root/'E022_fused-pairs/results/parallel-001/raw'
    trace=root/'E016_batch-flow/results/gpu-001/raw'
    refs=root/'E019_continuous-feed/results/refs-001/raw'
    masks=root/'E020_return-path/results/owners-001/raw'
    z=np.load(folder/'timeline.npz')
    with (folder/'grid.csv').open() as inp:
        table={r['key']:r for r in csv.DictReader(inp)}
    source=np.memmap(trace/'pages.i32','<i4','r')
    widths=np.array([0]+[i.bit_length()-(i&-i).bit_length()+1 for i in range(1,16)],'u1')
    for run in ('main-001','confirm-001'):
        for path in ('full','span'):
            name=f'{run}_parallel_cold_{path}'
            old=z[name];stats=z[name+'_stat'];n=0
            for rep in range(2):
                m=z[name+'_meta'][16*rep:16*rep+16].copy()
                w=z[name+'_work'][32*rep:32*rep+32].copy()
                pp=[];rr=[];ll=[];offset=0
                for t in m:
                    i,total,records,base=map(int,t[:4])
                    p=source[base:base+total]
                    r=np.fromfile(refs/f'64_{i}.i32','<i4')
                    lane=np.fromfile(masks/f'{i}.mask.u8','u1')
                    assert r.sum()==records and len(lane)==len(r)==len(p)==total
                    pp.append(p);rr.append(r)
                    ll.append(widths[lane] if path=='span' else np.full_like(lane,4))
                    t[1:4]=GRAIN,total-GRAIN,offset
                    offset+=total
                x,s=call(engine,m,w,np.concatenate(pp),np.concatenate(rr),np.concatenate(ll))
                np.testing.assert_array_equal(x[:,:26],old[rep*32:rep*32+32])
                np.testing.assert_array_equal(s,stats[rep])
                assert np.all(x[:,26]>=x[:,4]) and np.all(x[:,27]==0)
                n+=offset
            assert n==31143678
            np.testing.assert_allclose(2048e3/stats[:,0].sum(),float(table[name]['qps']),rtol=1e-12)
            print('PASS',name,n,'pages, 26 columns and all statistics bitwise identical, QPS',table[name]['qps'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--quick',action='store_true')
    args=p.parse_args()
    with TemporaryDirectory(prefix='e023-gate-') as d:
        lib=compile_engine(d)
        synthetic(lib)
        if not args.quick:archived(lib)
