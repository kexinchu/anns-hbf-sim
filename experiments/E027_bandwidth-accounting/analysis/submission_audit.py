"""T088. Recompute the memo's identities from local, read-only timing tables."""
import csv
from pathlib import Path
from statistics import mean

E = Path(__file__).resolve().parents[1]
SRC = E.parent / 'E021_software-feed'

def read(path, **keys):
    with path.open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in keys.items())]

def timing(mode):
    records = read(SRC/'results/confirm-001/raw/calibration.csv', mode=mode)
    assert len(records)==32
    return [mean(float(r[k]) for r in records)*1000
            for k in ('wall_ms','dev_ms','unscaled_ms','front_ms')]

def front(name):
    r, = read(SRC/'analysis/anchors.csv',run='confirm',key=name+'_full_2048_2_2_0_0')
    assert float(r['recall']) == 9735/10240
    return {k: float(v) for k,v in r.items() if k in
        ('qps','active_pct','useful_when_active','useful_gbs','wall_us','pages_q','front_us')}

a,b = timing('legacy'),timing('full')
x,y = front('paired'),front('graph')
assert abs(x['front_us'] - a[-1]) < 1e-5 and abs(y['front_us'] - b[-1]) < 1e-5
assert x['pages_q']==y['pages_q']
for r in [x,y]:
    assert abs(r['active_pct']*r['useful_when_active']/100-r['useful_gbs'])<1e-5
print('4060 wall, profiled kernels, residual, H200 front (us)',a,b)
print('Residual share of saved wall time (%)',100*(a[2]-b[2])/(a[0]-b[0]))
print('QPS delta (%), cycle saving (us)',100*(y['qps']/x['qps']-1),x['wall_us']-y['wall_us'])
print('Control, GPU publication',x,y)
r,=read(E/'results/replay-001/raw/grid.csv',case='head_span')
wire = int(r['wire_bytes'])/int(r['pages'])
print('Mean wire bytes per sensed page',wire)
print('If reading all four high-byte halves, remaining budget (B/page)',wire-2048)
print('Whole low half maximum fraction for any wire saving',wire/2048-1)
print('Independent uniform single-wave distinct units',20000*(1-(1-1/20000)**20000))
print('Toy two-slot residency upper bound at full segment boundary',2*20000/524288)
o=read(E.parent/'E026_route-gate/analysis/thresholds.csv',cohort='ordinary',pass_id='both')
assert len(o)==3
for z in o:
    assert abs(int(z['saved'])/int(z['pages'])*100 - float(z['saved_pct']))<1e-8
    print('Whole-list oracle only',z['threshold'],z['saved_pct'])
