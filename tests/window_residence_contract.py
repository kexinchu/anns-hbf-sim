"""Hand-derived boundary cases, independent sweep differential and negative tests."""
import copy, gzip, json, pathlib, sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from window_residence import windows
r=[{'id':1,'submit_ps':0,'complete_ps':3},
   {'id':2,'submit_ps':0,'complete_ps':7},
   {'id':3,'submit_ps':3,'complete_ps':9},
   {'id':4,'submit_ps':7,'complete_ps':12}]
w=windows(r,1,3,2)
assert [x['area_ps'] for x in w]==[6,8,4]
assert [x['cohort_residence_ps'] for x in w]==[3,7,6]
assert [(x['unfinished_age_start_ps'],x['unfinished_age_end_ps']) for x in w]==[(0,3),(3,4),(4,2)]
negative=[]
bad=copy.deepcopy(r);bad[1]['id']=1;negative.append((bad,1,3,2))
bad=copy.deepcopy(r);bad[1]['complete_ps']=3
tied=windows(bad,1,1,2);assert tied[0]['time_interval_completions']==2 and tied[0]['area_ps']==6
negative.append((bad,1,2,2)) # zero-duration adjacent rank windows
bad=copy.deepcopy(r);bad[0]['submit_ps']=-1;negative.append((bad,1,3,2))
bad=copy.deepcopy(r);bad[0]['complete_ps']=0;negative.append((bad,1,3,2))
bad=copy.deepcopy(r);bad[0]['submit_ps']=False;negative.append((bad,1,3,2))
negative.extend([(r,1,3,1),(r,1,5,2),(r,0,3,2)])
for args in negative:
    try: windows(*args)
    except AssertionError: pass
    else: raise AssertionError('bad residence input accepted')
reports=[]
for mode in ('service-v2','payload-v3'):
 for size in (256,4096):
    with gzip.open(ROOT/f'calibration/random-window-v2/{mode}-{size}.jsonl.gz','rt') as f:
        req=[r for line in f if (r:=json.loads(line))['kind']=='request']
    observed=windows(req)
    # Independent delta sweep, no clipping or cohort formula.
    deltas={}
    for r in req:
        for t,d in ((r['submit_ps'],1),(r['complete_ps'],-1)):deltas[t]=deltas.get(t,0)+d
    area=last=live=0;integral={0:0}
    for t,d in sorted(deltas.items()):
        area+=live*(t-last);last=t;live+=d;integral[t]=area
        assert 0<=live<=128
    assert live==0
    cut=0
    for item in observed:
        end=cut+item['duration_ps'];assert item['area_ps']==integral[end]-integral[cut];cut=end
    reports.append({'mode':mode,'bytes':size,'windows':observed})
if len(sys.argv)>1:
 pathlib.Path(sys.argv[1]).write_text(json.dumps({'cases':reports,'fit_performed':False,
 'causal_mechanism_identified':False,'hardware_calibrated':False,'performance_ready':False},indent=2)+'\n')
print('PASS: hand-derived boundary example, 8 negatives, 32 clipped/sweep window differentials')

# Independent integer-time occupancy oracle, including idle gaps that hide bursts.
import random
rng=random.Random(20261129)
for trial in range(200):
    sample=[]
    for identity in range(rng.randrange(2,12)):
        start=rng.randrange(0,30)
        sample.append(dict(id=identity,submit_ps=start,complete_ps=start+rng.randrange(1,12)))
    peak=max(sum(r['submit_ps']<=t<r['complete_ps'] for r in sample) for t in range(42))
    windows(sample,len(sample),1,peak)
    if peak>1:
        try: windows(sample,len(sample),1,peak-1)
        except AssertionError as e: assert str(e)=='instantaneous QD bound'
        else: raise AssertionError('transient overflow accepted')
red=json.loads((ROOT/'calibration/window-peak-v1/red.json').read_text())
try: windows(red['invalid_requests'],2,1,1)
except AssertionError as e: assert str(e)=='instantaneous QD bound'
else: raise AssertionError('idle-hidden QD overflow accepted')
# Same-time completion and resubmission are legal under half-open lifetimes.
windows([dict(id=1,submit_ps=0,complete_ps=1),dict(id=2,submit_ps=1,complete_ps=2)],2,1,1)
print('PASS: 200 independent time-grid peak differentials, hidden-burst rejection, same-time reuse')
