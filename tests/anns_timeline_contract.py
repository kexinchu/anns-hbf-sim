import sys,pathlib,random,math,json
from fractions import Fraction
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from anns_timeline import simulate
# Independent exact time-stepped processor-sharing oracle. Six is divisible by
# every possible active population (1..3). No production scheduler imported.
rng=random.Random(61001)
for trial in range(200):
 sizes=[rng.randint(1,8) for _ in range(rng.randint(1,3))]
 jobs=[dict(id=i,sm=0,arrival_ns=0,stages=[dict(id=0,kind='compute',service_ns=n)]) for i,n in enumerate(sizes)]
 remaining=[Fraction(n) for n in sizes];finished={};t=Fraction(0)
 while any(x>0 for x in remaining):
  live=[i for i,x in enumerate(remaining) if x>0];t+=Fraction(1,6)
  for i in live:
   remaining[i]-=Fraction(1,6*len(live))
   if remaining[i]==0:finished[i]=t
 result=simulate(jobs,resident_ctas=3,sharing='processor_sharing')
 assert all(math.isclose(q['finish_ns'],float(finished[q['id']])) for q in result['queries'])
jobs=[dict(id=0,sm=0,arrival_ns=0,stages=[dict(id='a',kind='payload_inclusive',service_ns=10)]),dict(id=1,sm=0,arrival_ns=5,stages=[dict(id='a',kind='compute',service_ns=5)])]
r=simulate(jobs,resident_ctas=2,sharing='processor_sharing');assert [q['finish_ns'] for q in r['queries']]==[15,15]
r=simulate(jobs,resident_ctas=1,sharing='processor_sharing');assert r['queries'][1]['admission_ns']==10 and r['makespan_ns']==15
r=simulate(jobs,resident_ctas=2,sharing='ideal_overlap');assert r['makespan_ns']==10
jobs[1]['sm']=1;assert simulate(jobs,resident_ctas=1,sharing='processor_sharing')['makespan_ns']==10
n=0
for bad in ['whole_gpu','hbm_extra','wall_time']:
 jobs[0]['stages'][0]['kind']=bad
 try:simulate(jobs,resident_ctas=1,sharing='processor_sharing')
 except ValueError:n+=1
 else:raise AssertionError('double charge accepted')
jobs[0]['stages'][0]['kind']='compute'
for args in [(0,'processor_sharing'),(1,'guess')]:
 try:simulate(jobs,resident_ctas=args[0],sharing=args[1])
 except ValueError:n+=1
 else:raise AssertionError('invalid scenario')
jobs[0]['stages']*=2
try:simulate(jobs,resident_ctas=1,sharing='processor_sharing')
except ValueError:n+=1
else:raise AssertionError('duplicate charge')
print(json.dumps(dict(independent_schedules=200,negative_tests=n,hardware_accepted=False)))

# Launch envelope is external to SM sharing and admission.
a=[dict(id=i,sm=0,arrival_ns=0,stages=[dict(id=0,kind='launch_residual',service_ns=5),dict(id=1,kind='compute',service_ns=10)]) for i in range(2)]
r=simulate(a,resident_ctas=2,sharing='processor_sharing');assert r['makespan_ns']==25 and all(q['admission_ns']==5 for q in r['queries'])
assert all(e['sm'] is None for e in r['events'] if e['kind']=='launch_residual')
a[0]['stages']=[dict(id=0,kind='compute',service_ns=1e-10)];r=simulate(a[:1],resident_ctas=1,sharing='processor_sharing');assert r['makespan_ns']==1e-10
print('PASS external launch accounting and sub-nanosecond service')
