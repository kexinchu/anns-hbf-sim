"""Independently apply the four-slice selection rule to stage-matched clocks."""
import argparse
import csv
import json
from pathlib import Path

GR=(65536,131072,262144,524288)


def review(dirs,scenario):
    contrasts={g:[] for g in GR}
    for directory in dirs:
        with (directory/'passes.csv').open() as f:
            data={(int(r['grain']),r['rep']):r for r in csv.DictReader(f) if r['scenario']==scenario}
        assert len(data)==15
        for grain in GR:
            pair={}
            for rep in ('0','1','both'):
                base,row=data[0,rep],data[grain,rep]
                q,p=[float(row[k]) for k in ('qps','p99_ms')]
                qref,pref=[float(base[k]) for k in ('qps','p99_ms')]
                assert 0<=q and 0<=p and float(row['memory_bytes'])<=7*2**30 and float(row['mean_ms'])<=10
                pair[rep]=dict(gain_pct=100*(q/qref-1),p99_gain_us=1000*(pref-p),qps=q,p99_ms=p)
            contrasts[grain].append(pair)
    eligible=[g for g,v in contrasts.items() if all(x[t]['gain_pct']>0 and x[t]['p99_gain_us']>0
             for x in v for t in ('0','1'))]
    selected=max(eligible,key=lambda g:contrasts[g][-1]['both']['qps']) if eligible else 0
    return dict(selected=selected,eligible=eligible,contrasts=contrasts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',nargs=2,type=Path)
    a=p.parse_args()
    print(json.dumps({s:review(a.raw,s) for s in ('held','early')},indent=2))
