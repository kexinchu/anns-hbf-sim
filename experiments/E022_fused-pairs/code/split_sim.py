"""Change only the preparation fee. All 80,870,579 original scores remain."""
import csv,sys
from pathlib import Path
from statistics import median
from collections import defaultdict
from replay import replay
E=Path(__file__).resolve().parents[1];out=Path(sys.argv[1])
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
samples=defaultdict(list)
for x in read(E/'results'/sys.argv[2]/'raw/split.csv'):
    samples[int(x['i']),int(x['block']),x['mode']].append(x)
assert len(samples)==32*4*2
for key,group in samples.items():
    assert sorted(int(x['trial']) for x in group)==list(range(7))
    assert all(r['meta_sha']==group[0]['meta_sha'] for r in samples[key[0],0,'old'])
def md(i,b,m,k):return median(float(x[k]) for x in samples[i,b,m])
base_dev,=[float(x['prep_device']) for x in read(E.parent/'E018_streaming-slots/results/sim-001/raw/gpu_fit.csv') if (x['b'],x['mib'])==('64','2048')]
with (out/'bills.csv').open('x') as f:
    w=None
    for b,run in enumerate(sys.argv[3:5]):
        for x in read(E/'results'/run/'raw/bills.csv'):
            if x['case']!='control':continue
            if w is None:
                w=csv.DictWriter(f,fieldnames=x.keys());w.writeheader()
            w.writerow(x)
            i=int(x['i']);prep=float(x['prep_ms'])
            for block,tag in [(b,'parallel'),(b+2,'parallel_cold')]:
                v=md(i,block,'parallel','device_ms')
                # Preserve the E018 host residual; cap credit at the measured
                # cost of the old device work. Neither kernel is accelerated.
                delta=max(v-base_dev,v-md(i,block,'old','device_ms'))
                w.writerow(dict(x,case=tag,prep_ms=prep+delta))
                dw=md(i,block,'parallel','wall_ms')-md(i,block,'old','wall_ms')
                w.writerow(dict(x,case=tag+'_wall',prep_ms=max(v,prep+dw)))
replay(out,out/'bills.csv')
