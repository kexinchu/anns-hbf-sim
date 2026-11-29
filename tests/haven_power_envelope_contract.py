"""Unit-level energy accounting and negative source-interpretation tests."""
import copy,json,pathlib,random,sys
from fractions import Fraction as F
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_power_envelope import bandwidth_cap,audit
source=json.loads((ROOT/'calibration/haven-figure8-v1/source-intervals.json').read_text())
assert bandwidth_cap(30,30,460)==125
assert bandwidth_cap(3,30,460)==460
assert bandwidth_cap(3,3,460)==125
rng=random.Random(260301175)
for _ in range(200):
 e,p,cap=[rng.randint(1,1000) for _ in range(3)]
 # Independently compute joules per 4096-byte read and seconds per page.
 joules=F(e*4096*8,10**12);seconds=joules/p
 bytes_second=F(4096)/seconds
 assert bandwidth_cap(e,p,cap)==min(F(cap),bytes_second/10**9)
negative=0
for triple in [(0,30,460),(-1,30,460),(3,0,460),(3,30,0),(True,30,460),('nan',30,460),('inf',30,460)]:
 try:bandwidth_cap(*triple)
 except ValueError:negative+=1
 else:raise AssertionError('invalid quantity accepted')
for change in ('missing','duplicate','energy_units','bandwidth_units','reversed','fitted'):
 bad=copy.deepcopy(source)
 if change=='missing':bad['rows'].pop()
 elif change=='duplicate':bad['rows'][-1]=bad['rows'][0]
 elif change=='energy_units':bad['rows'][0]['energy_pJ_per_bit']=['2600','3000']
 elif change=='bandwidth_units':bad['rows'][0]['internal_power_limited_GBps']=[1180000,1260000]
 elif change=='reversed':bad['rows'][0]['read_latency_ns']=[240,200]
 else:bad['fit_performed']=True
 try:audit(bad)
 except ValueError:negative+=1
 else:raise AssertionError('invalid source interpretation accepted')
report=audit(source);assert len(report['points'])==15
assert sum(p['internal_definitely_exceeds_interface'] for p in report['points'])==14
assert all(F(p['conservative_interface_upper_GBps'])<=460 for p in report['points'])
base=next(p for p in report['points'] if (p['page_KiB'],p['blocks'])==(4,64))
assert F(base['latency_ns'][0])<=600<=F(base['latency_ns'][1])<2720
assert report['fit_performed']==report['hardware_calibrated']==report['paper_curve_reproduced']==report['performance_ready']==False
print(f'PASS: 200 independent energy/page identities, {negative} negatives, 15 source intervals; no calibration claim')
