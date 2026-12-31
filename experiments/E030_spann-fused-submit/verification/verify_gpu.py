"""Independent GPU artifact audit. Only run this verification on the CPU."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from contracts import OLD,ROOT

CHECK = Path(__file__).resolve().parent
SPANN = ROOT/'build/tier30/spann'
EXP = ROOT/'experiments'
ROW_COUNT = 30_000_000


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


@lru_cache(maxsize=1)
def original_payload_source():
    posts=np.memmap(SPANN/'posting_ids.i32',mode='r',dtype='<i4')
    with np.load(SPANN/'directory.npz') as z:
        ends=z['record_offsets']
    owner_key=np.full(ROW_COUNT,2**51-1,dtype='<u8')
    for h in range(len(ends)-2,-1,-1):
        ids=posts[ends[h]:ends[h+1]]
        owner_key[ids] = owner_key[ids]//(2**17)+np.uint64(h*2**34)
    inverse=np.argsort(owner_key,kind='stable').astype('<i4')
    del owner_key
    pos=np.empty(ROW_COUNT,'<i4')
    pos[inverse]=np.arange(ROW_COUNT,dtype='<i4')
    sha=json.loads((EXP/'E004_single-copy-layout/results/layout-001/raw/input-sha256.json').read_text())['tuple-slot']
    assert digest(pos)==sha
    raw=np.memmap(ROOT/'build/laion-ivf/scale/data/30m.f16','u1','r',shape=(ROW_COUNT,1024))
    return inverse,raw


def verify(raw,source):
    summary=json.loads((raw/'summary.json').read_text())
    checks=read(raw/'checks.csv')
    times=read(raw/'timing.csv')
    modes=summary['modes']
    repetitions=summary['repeats']
    with np.load(OLD/'trace.npz') as z:
        cuts=z['cuts']
    pg=np.memmap(OLD/'old.pages.i32','<i4','r')
    side=np.memmap(OLD/'masks.u8','u1','r',shape=(len(pg),))
    counts=read(OLD/'counts.csv')
    ref={(int(r['b']),int(r['j'])):r for r in counts if r['mode']=='base'}
    with np.load(SPANN/'staged/p35.npz') as z:
        ranks,active = z['selected_heads'], z['active']
    with np.load(SPANN/'directory.npz') as z:
        offsets=z['record_offsets']
    mask_width=np.array([0]+[i.bit_length()-(i & -i).bit_length()+1 for i in range(1,16)],'<i4')
    mask_start=np.array([0]+[(i&-i).bit_length()-1 for i in range(1,16)],'<i4')
    check_by_batch=defaultdict(list)
    for row in checks:
        check_by_batch[int(row['j'])].append(row)
    samples=defaultdict(dict)
    for r in times:
        key=int(r['j']),int(r['trial'])
        assert r['mode'] not in samples[key] and float(r['device_us'])>0 and float(r['wall_us'])>0
        samples[key][r['mode']]=r
    assert len(check_by_batch)==summary['batches']
    assert len(samples)==len(check_by_batch)*repetitions
    paired=defaultdict(list)
    for j,group in sorted(check_by_batch.items()):
        assert sorted(r['mode'] for r in group)==sorted(modes)
        sl=slice(*cuts[j:j+2])
        pages,masks=pg[sl],side[sl]
        n=len(pages)
        first=mask_start[masks]
        widths=mask_width[masks]
        assert np.all(np.diff(pages)>0)
        position=np.arange(n,dtype='<i4')
        marker=int(group[0]['slot_sentinel'])
        slots=np.full(7_500_000,marker,'<i4')
        slots[pages]=position
        ix=slice(j*64,(j+1)*64)
        on=active[ix]; heads=ranks[ix][on]
        meta=np.zeros((64*35,4),dtype='<i4')
        meta[:len(heads),1]=offsets[heads+1]-offsets[heads]
        meta[:len(heads),2]=np.nonzero(on)[0]
        meta[:len(heads),3]=offsets[heads]
        _,locations=np.unique(masks,return_index=True)
        sampled=np.unique(np.r_[0,locations,n-1]).astype('<i4')
        common=dict(page_sha=digest(pages),slot_sha=digest(position),slot_full_sha=digest(slots),
                    sample_slots_sha=digest(sampled),meta_sha=digest(meta))
        if source:
            inverse,data=original_payload_source()
            ids=inverse[4*pages[sampled,None]+np.arange(4)]
            content=data[ids]
            common['sample_payload_sha']=digest(content)
        for r in group:
            e=int(r['epoch'])
            assert e>0 and int(r['n'])==n and int(r['records'])==sum(int(ref[j,g]['records']) for g in (0,1))
            assert int(r['rows'])==sum(int(ref[j,g]['rows']) for g in (0,1))
            assert int(r['lists'])==len(heads) and int(r['sample_pages'])==len(sampled)
            assert int(r['rep'])==j//16 and int(r['lo'])==(j%16)*64
            assert all(r[k]==sha for k,sha in common.items())
            span = r['path']=='span'
            addr=(pages*32+first*8+widths) if span else pages
            sq=np.column_stack((addr,position,np.ones(n,'<i4'),np.full(n,e,'<i4')))
            assert digest(sq)==r['sq_sha']
            assert digest(masks if span else np.full(n,15,'u1'))==r['mask_sha']
            assert digest(np.array([e,n,n,0],'<i4'))==r['bell_sha']
            assert int(r['span_rows'])==(int(widths.sum()) if span else 4*n)
            want=(np.arange(4)>=first[sampled,None])&(np.arange(4)<(first[sampled]+widths[sampled])[:,None])
            if not span: want[:]=True
            assert int(r['sample_return_bytes'])==int(want.sum())*1024
            if source:
                assert digest(np.where(want[:,:,None],content,np.uint8(0xA7)))==r['landed_sha']
        for t in range(repetitions):
            trial=samples[j,t]
            assert set(trial)==set(modes)
            assert sorted(int(v['order']) for v in trial.values())==list(range(len(modes)))
            assert len({v['epoch'] for v in trial.values()})==1
        for m in modes:
            if not m.startswith('old'):
                pre='old_'+m.split('_')[1]
                a, b = [[float(samples[j,t][arm]['device_us']) for t in range(repetitions)] for arm in (pre,m)]
                paired[m].append([np.median(a),np.median(b),np.median(np.subtract(b,a))])
    result=dict(batches=len(check_by_batch),timed=len(times),compared_descriptors=sum(int(r['n']) for r in checks),
                actual_peak=int(summary['peak_bytes']),index_bytes=int(summary['index_bytes']),measurements={})
    assert 7*2**30 >= result['actual_peak']
    assert summary['fused_scratch_bytes']==4*(937500+3664)
    assert summary['old_scratch_bytes']==4*(234375*2+917)
    assert sum(summary['index_components'].values())==summary['index_bytes']
    for m,rows in paired.items():
        a,b,medpair=np.transpose(rows)
        delta=b-a
        result['measurements'][m]=dict(old_gpu_us=a.mean(),new_gpu_us=b.mean(),difference_of_medians_us=delta.mean(),
             paired_trial_delta_us=medpair.mean(),batches_faster=int(np.sum(medpair<0)),
             passes_mean_paired_delta_us=[v.mean() for v in np.array_split(medpair,2)])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path,nargs='+')
    p.add_argument('--source',action='store_true',help='rebuild E004 map and verify real payload bytes and sentinels')
    a=p.parse_args()
    print(json.dumps({str(d):verify(d,a.source) for d in a.raw},indent=2))
