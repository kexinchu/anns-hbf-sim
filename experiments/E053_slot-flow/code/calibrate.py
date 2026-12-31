"""Conservative paired GPU sensitivity: increase but never discount per-batch free cost."""
import csv, json, sys
from collections import defaultdict
from statistics import median
from pathlib import Path
import replay
from replay import E, sha, TICKS_US, GRAIN, frozen
base_price=replay.write_fees

def readings():
    path=frozen(E/'results/score-003','scores.csv')
    obs=defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            key=tuple(int(row[k]) for k in ('cut','rep','batch','group','busy'))
            obs[key].append(float(row['cuda_ms']))
    assert len(obs)==4*32*2*2 and all(len(x)==3 for x in obs.values())
    return {k:median(v) for k,v in obs.items()}

def fitted(root,target,cut,tax):
    fees=base_price(root,target.parent/'original-split.csv',cut,tax)
    readings_ms=readings()
    events=[]
    for a,b in zip(fees[::2],fees[1::2]):
        r,k=a['rep'],a['batch']
        def ms(width,mode):
            return [readings_ms[width,r,k,j,mode] for j in (0,1)]
        t=ms(cut,0);t0=ms(GRAIN,0)
        ratio=sum(t)/sum(t0)
        mult=max(1,ratio)
        original=a['free_ticks']+b['free_ticks']
        new_total=round(original*mult)
        first=round(new_total*t[0]/sum(t))
        for f,n in ((a,first),(b,new_total-first)):
            f['free_ticks']=n
            f['busy_ticks']=max(n,f['busy_ticks'])
        events.append(dict(cut=cut,rep=r,batch=k,control_ms=sum(t0),cut_ms=sum(t),ratio=ratio,
            stress_ratio=sum(ms(cut,1))/sum(ms(GRAIN,1)),mult=mult,delta_us=(new_total-original)/TICKS_US))
    for dest,records in [(target,fees),(target.parent/'fit.csv',events)]:
        with dest.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
            w.writeheader();w.writerows(records)
    return fees

def main():
    out=Path(sys.argv[1])
    deps=[frozen(E/'results/score-003',f) for f in ('scores.csv','checks.csv','stats.json')]
    deps.append(E/'configs/calibration.md')
    (out/'fit-inputs.json').write_text(json.dumps({str(f):sha(f) for f in deps},indent=2))
    replay.write_fees=fitted
    replay.main()
if __name__=='__main__':main()
