"""Independently recalculate matched CUDA draws and victim-wordline counters from the archive."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location("wordline_ledger",HERE/"replay.py")
wl=importlib.util.module_from_spec(spec)
spec.loader.exec_module(wl)


def examples(path,linear,reversed_,max_items=3):
    pages=defaultdict(list)
    with gzip.open(path,'rt') as f:
        for line in f:
            row=line.split()
            if row[:2]!=['NAND','sense-issue']: continue
            ch,die,bank,block,offset=map(int,row[4:9])
            pages[wl.block_id(ch,die,bank,block)].append(offset)
    findings=[]
    for first,offsets in pages.items():
        exposures=[]
        for m in (linear,reversed_):
            peak={v:sum(2 for p in offsets if abs(m[p]-v)==1) for v in set(m[:wl.prefix(first)])}
            exposures.append(dict(peak=max(peak.values()),maximizers=[k for k,v in peak.items() if v==max(peak.values())]))
        if exposures[0]['peak']>=4 and exposures[1]['peak']<4:
            findings.append(dict(first_logical_page=first,demand_offsets=offsets,linear=exposures[0],reversed=exposures[1]))
    return findings[:max_items]


def check(args):
    main=json.loads((args.folder/'result.json').read_text())
    base=np.load(args.archive/'data/base.npy',mmap_mode='r')
    truth=np.load(args.archive/'graph-v1/truth.npy',mmap_mode='r')[0].tolist()
    maps={}
    for name in ('linear','reversed'):
        f=(args.folder/(name+'.profile')).read_text().splitlines()
        assert f[:5]==['threshold 4','self 0','adjacent 2','other 0','map']
        rows=[list(map(int,x.split())) for x in f[5:]]
        assert [x[:2] for x in rows]==[[i,0] for i in range(256)]
        maps[name]=[x[2] for x in rows]
    assert maps['linear']==[i//4 for i in range(256)]
    assert maps['reversed']==[sum(((v>>k)&1)<<(5-k) for k in range(6)) for v in maps['linear']]
    for arm in wl.ARMS:
        plan=json.load(gzip.open(args.ref/(arm+'-resident.json.gz'),'rt'))
        assert truth==plan['answer']
        same={}
        for name in wl.CASES:
            key=arm+'-'+name
            r=json.loads((args.folder/(key+'.json')).read_text())
            assert r['answer']==main['records'][key]['answer']==truth
            trace=args.folder/r['events']
            assert r['events_sha256']==wl.sha256(trace)
            media=0
            page_file=args.folder/r['pages']
            assert r['pages_sha256']==wl.sha256(page_file)
            observed=0
            with gzip.open(page_file,'rt') as f:
                data=csv.DictReader(f,delimiter='\t')
                prev_time=0
                for k,(phase,group) in enumerate(zip(r['rounds'],plan['groups'],strict=True)):
                    assert phase['offered_ps']>=prev_time
                    collected=set()
                    for _ in group:
                        row=next(data)
                        page,ready=int(row['original_page']),int(row['ready_ps'])
                        assert int(row['round'])==k and ready>=max(prev_time,phase['offered_ps'])
                        assert row['sha256']==plan['payload_sha256'][str(page)]
                        assert row['sha256']==hashlib.sha256(base[2*page:2*page+2]).hexdigest()
                        assert page not in collected
                        collected.add(page)
                        prev_time=ready
                        observed+=1
                    assert collected==set(group) and prev_time==phase['last_ps']
                    media+=prev_time-phase['offered_ps']
                assert next(data,None) is None and media==r['media_ps'] and observed==r['checked_pages']
            physical,pressure=wl.trace_counts(trace,0)
            assert physical==r['physical'] and pressure['migration_commits']==r['ftl']['refreshes']
            if name!='off':
                counters,blocks,programs=wl.audit(trace,name)
                assert counters==r['wl'] and blocks==r['crossed_logical_blocks'] and programs==r['ftl']['programs']
                same[name]=set(blocks)
                assert programs==sum(wl.prefix(first) for first in blocks)
            else:
                assert r['wl'] is None and not r['ftl']['refreshes']
                for m in maps: assert wl.audit(trace,m,shadow=True)[0]==r['fixed_no_maintenance_projections'][m]
                ref_trace=trace
        yield arm,dict(checked_queries=3,ordered_top10=truth,shared_foreground_blocks=len(same['linear']&same['reversed']),
                       linear_only_blocks=len(same['linear']-same['reversed']),reversed_only_blocks=len(same['reversed']-same['linear']),
                       fixed_demand_examples=examples(ref_trace,maps['linear'],maps['reversed']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=ROOT/'build/laion-ivf')
    p.add_argument('--ref',type=Path,default=ROOT/'calibration/laion-cecc')
    p.add_argument('--folder',type=Path,default=HERE)
    a=p.parse_args()
    d=dict(check(a))
    (a.folder/'independent.json').write_text(json.dumps(d,indent=2)+'\n')
    print('Verified all six complete queries, both physical victim maps, and all ordered answers.')
