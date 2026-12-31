"""Reconstruct E031's generation-specific descriptors, capped slot table and all publications."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from heap import ROOT,EXP
from replay import GR,calibration,rows

REF=EXP/'E025_shared-page/results/gpu-001/raw'


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def check(raw,smoke):
    summary=json.loads((raw/'summary.json').read_text())
    edges=json.loads((raw/'boundaries.json').read_text())
    assert [(r['grain'],r['expected'],r['cq']) for r in edges]==[
        (g,n,max(n,0)) for g in (0,4) for n in (9,4,0,-10,5)]
    assert all(r['epoch']==100+i%5 for i,r in enumerate(edges))
    with np.load(REF/'trace.npz') as f:
        cuts=f['cuts']
    pages=np.memmap(REF/'old.pages.i32','<i4','r')
    masks=np.memmap(REF/'masks.u8','u1','r',shape=pages.shape)
    counts=rows(REF/'counts.csv')
    selected=[0,16] if smoke else range(32)
    assert int(summary['batches'])==len(selected) and summary['grains']==list(GR)
    assert summary['eviction_bytes']==(64<<20) and summary['peak_bytes']<=(7<<30)
    assert summary['warmups']==(1 if smoke else 2) and summary['repeats']==(1 if smoke else 7)
    assert summary['extra_production_bytes']=={str(g):0 if not g else 20*((1<<20)//g)+4 for g in GR}
    assert summary['measurement_stamp_bytes']=={str(g):8*(2+((1<<20)//g if g else 1)) for g in GR}
    checks=rows(raw/'checks.csv'); timings=rows(raw/'timing.csv')
    assert len({int(r['epoch']) for r in timings+checks})==len(timings)+len(checks)
    assert len(checks)==len(selected)*5 and len(timings)==len(checks)*summary['repeats']
    root=ROOT/'build/tier30/spann'
    with np.load(root/'staged/p35.npz') as f:
        choices,on = f['selected_heads'],f['active']
    with np.load(root/'directory.npz') as f:
        offsets=f['record_offsets']
    masklo=np.array([0]+[(x&-x).bit_length()-1 for x in range(1,16)],'<i4')
    maskw=np.array([0]+[x.bit_length()-(x&-x).bit_length()+1 for x in range(1,16)],'<i4')
    total=0
    for batch in selected:
        ss=slice(*cuts[batch:batch+2]); page=pages[ss]; mask=masks[ss]; n=len(page)
        assert np.all(np.diff(page)>0) and mask.min()>0 and mask.max()<=15
        base=[r for r in counts if r['mode']=='base' and int(r['b'])==batch]
        assert len(base)==2 and sum(int(r['pages']) for r in base)==n
        expected={k:sum(int(r[k]) for r in base) for k in ('rows','records','span_rows')}
        lookup=np.full(7_500_000,-1,'<i4')
        pos=np.arange(n,dtype='<i4')
        lookup[page]=pos
        ix=slice(64*batch,64*(batch+1))
        live=on[ix]; heads=choices[ix][live]
        meta=np.zeros((2240,4),'<i4')
        meta[:len(heads),1:]=np.column_stack((offsets[heads+1]-offsets[heads],np.nonzero(live)[0],offsets[heads]))
        d=np.empty((n,4),'<i4')
        d[:,0]=32*page+8*masklo[mask]+maskw[mask]
        d[:,1]=pos;d[:,2]=1
        cq=np.empty((n,2),'<i4');cq[:,1]=1
        common={k:digest(a) for k,a in dict(page_sha=page,mask_sha=mask,meta_sha=meta,
                                               slot_full_sha=lookup,sq_address_sha=d[:,0]).items()}
        got=[r for r in checks if int(r['batch'])==batch]
        assert {int(r['grain']) for r in got}==set(GR)
        assert expected['span_rows']==int(maskw[mask].sum())
        for r in got:
            g=int(r['grain']); epoch=int(r['epoch'])
            end=list(range(g,n,g))+[n] if g else [n]
            ds=np.array([[epoch,e,n,0] for e in end],'<i4')
            d[:,3]=epoch; cq[:,0]=epoch
            values=dict(n=n,ranges=len(end),completions=n,prefix_errors=0,slot_sentinel=-1,
                        rep=batch//16,lo=(batch%16)*64,**expected)
            assert all(int(r[k])==v for k,v in values.items()), (batch,g,values)
            hashes=dict(**common,bell_sha=digest(ds[-1]),ranges_sha=digest(ds),cq_sha=digest(cq),sq_sha=digest(d))
            assert all(r[k]==v for k,v in hashes.items()), (batch,g,[k for k in hashes if r[k]!=hashes[k]])
            total+=n
        for t in range(summary['repeats']):
            pair=[r for r in timings if int(r['batch'])==batch and int(r['trial'])==t]
            assert {int(r['grain']) for r in pair}==set(GR)
            assert sorted(int(r['order']) for r in pair)==list(range(5))
            for r in pair:
                assert int(r['clock_first'])==(batch+int(r['order'])+t+bool(summary['reverse']))%2
                for field in ('production_event_us','production_wall_us','event_us','wall_us'):
                    assert np.isfinite(float(r[field])) and float(r[field])>0
    data={}
    if not smoke:
        means,ntrials=calibration(raw)
        for g in GR:
            data[g]={k:float(np.mean([means[b,g][k] for b in selected])) for k in ('prod','first','event','delta')}
            data[g]['mean_paired_clock_overhead_us']=float(np.mean([np.median([
                float(r['event_us'])-float(r['production_event_us']) for r in timings
                if int(r['grain'])==g and int(r['batch'])==b]) for b in selected]))
    return dict(batches=len(selected),grains=len(GR),timings=len(timings),source_rows_compared=total,
                actual_peak=summary['peak_bytes'],boundary_cases=len(edges),measured_gpu_us=data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',nargs='+',type=Path)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    print(json.dumps({str(path):check(path,a.smoke) for path in a.raw},indent=2))
