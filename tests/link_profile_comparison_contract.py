"""Independent rational service bounds, plus corrupt profile negative controls."""
import copy, json, pathlib, sys
from fractions import Fraction
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from compare_link_profiles import check, derived, PIN, SHA
r=json.loads((ROOT/'calibration/link-profile-comparison-v1/result.json').read_text())
assert r['upstream_commit']==PIN and r['donor_sha256']==SHA
rows=r['profiles']; check(rows)
assert r['analytical_normalization']==derived(rows)
for x in r['analytical_normalization']:
    for name,index in [('eventlab',3),('hbfsim',4)]:
        rate=rows[x['grade']-1][index]
        ideal=Fraction(x['payload_bytes']*1000,rate)
        measured=x[name+'_ps']
        assert measured-1 < ideal <= measured
        assert x[name+'_max_GBps']==rate*rows[x['grade']-1][2]
assert not r['fit_cases']
assert all(r[k] is False for k in ('hardware_calibrated','paper_curve_reproduced','performance_ready'))
negative=0
for grade in range(3):
    for column in range(5):
        bad=copy.deepcopy(rows);bad[grade][column]+=1
        try: check(bad)
        except ValueError: negative+=1
        else: raise AssertionError('corrupted profile accepted')
for bad in (rows[:-1],rows+rows[:1],list(reversed(rows))):
    try:check(bad)
    except ValueError:negative+=1
    else:raise AssertionError('wrong grade coverage accepted')
assert negative==18
print('PASS: nine analytical pairs independently bounded by exact rationals; 18 corruptions rejected')
