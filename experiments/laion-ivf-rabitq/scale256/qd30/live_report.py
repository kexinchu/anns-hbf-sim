"""Export every live-GPU test, including loads above the latency ceiling."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

WORK=Path('build/qd30')
FIG=Path(__file__).resolve().parents[1]/'figure'

def write(name,rows):
    with (FIG/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)

def main():
    rows=[]
    groups=defaultdict(list)
    for source in ('serial-live','serial-anchors','pipeline-live','pipeline-cross'):
        result=json.loads((WORK/(source+'.json')).read_text())
        for r in result['rows']:
            w=r.get('workers',1)
            policy='serial' if w==1 else ('paired' if r.get('mode')==3 else 'pipeline')
            case=dict(source=source,policy=policy,b=r['b'],qd=r['qd'],workers=w,offered_qps=r['rate'])
            base=dict(**case,seed=r['seed'],passed=r['passed'],completed_qps=r['completed_qps'],
                      mean_ms=r.get('mean_ms',r.get('lat_ms')),late_mean_ms=r['late_mean_ms'],
                      p99_ms=r['p99_ms'],tier_GBps=r['tier_GBps'],peak_gib=result['peak_gib'],
                      dual_wall=r.get('dual_wall'),dual_in_media=r.get('dual_in_media'))
            rows.append(base);groups[tuple(case.items())].append(base)
    write('hbf30_live_trials.csv',rows)
    means=[]
    for case,pair in groups.items():
        assert len(pair)==2 and len({x['seed'] for x in pair})==2
        r=dict(case)
        r['both_passed']=all(t['passed'] for t in pair)
        for k in ('completed_qps','mean_ms','p99_ms','tier_GBps','dual_wall','dual_in_media'):
            vals=[x[k] for x in pair if x[k] is not None]
            r[k]=mean(vals) if vals else None
        r['worst_window_ms']=max(max(t['mean_ms'],t['late_mean_ms']) for t in pair)
        means.append(r)
    write('hbf30_live_summary.csv',means)

if __name__=='__main__':main()
