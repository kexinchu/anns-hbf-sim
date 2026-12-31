"""Check peer-stream CUDA observations and paired background-copy diagnostics."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from replay import GR


def live(raw):
    data=json.loads((raw/'live.json').read_text())
    assert len(data)==len({r['epoch'] for r in data})==10
    assert {(r['batch'],r['grain']) for r in data}=={(b,g) for b in (0,15) for g in GR}
    for b in (0,15):
        n,={r['pages'] for r in data if r['batch']==b}
        assert 0<n<=1<<20
        for r in (x for x in data if x['batch']==b):
            g=r['grain']; k=(n+g-1)//g if g else 1
            assert r['segments']==k and r['saw_first_before_final']==(k>1)
            assert r['first_to_last_observation_us']>=0
    return data


def background(raw):
    with (raw/'probe.csv').open() as f:
        data=list(csv.DictReader(f))
    short=json.loads((raw/'probe.json').read_text())
    assert len(data)==2*3*11 and len(short)==2
    stats=[]
    for summary in short:
        b=summary['batch']
        lookup={(int(r['trial']),r['mode']):r for r in data if int(r['batch'])==b}
        assert set(lookup)=={(t,m) for t in range(11) for m in ('joint','copy','score')}
        assert len({(v['refs'],v['rx_bytes']) for v in lookup.values()})==1
        solo=[];joint=[];reads=[];ov=[];paired=[]
        for t in range(11):
            a,z,c=[lookup[t,x] for x in ('score','joint','copy')]
            sa,sz,cz,cc=map(float,(a['score_us'],z['score_us'],z['copy_us'],c['copy_us']))
            ov.append(float(z['overlap_us']))
            assert 0<=ov[-1]<=min(sz,cz)+1e-8 and min(sa,sz,cz,cc)>0
            solo.append(sa); joint.append(sz); reads.append(cc); paired.append(sz-sa)
        want=dict(solo_score_us=median(solo),joint_score_us=median(joint),isolated_copy_us=median(reads),
                  paired_penalty_us=median(paired),overlap_us=median(ov))
        np.testing.assert_allclose([summary[k] for k in want],list(want.values()))
        stats.append(dict(batch=b,**want,penalty_pct=100*median(paired)/median(solo)))
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live',type=Path)
    p.add_argument('--probe',type=Path)
    args=p.parse_args()
    print(json.dumps(dict(live=live(args.live) if args.live else None,
                          probe=background(args.probe) if args.probe else None),indent=2))
