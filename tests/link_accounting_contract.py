"""Independent integer timing/byte oracle for actual DeviceDriver trace events."""
import json,pathlib,subprocess,sys,copy
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
r=subprocess.run([exe],capture_output=True,text=True,timeout=30);(out/'trace.jsonl').write_text(r.stdout);(out/'stderr.txt').write_text(r.stderr);assert r.returncode==0,r.stderr
def check(cfg,events):
 rate={1:48,2:94,3:188}[cfg['grade']];req=(16000+rate-1)//rate;resp=((64+cfg['response_control'])*1000+rate-1)//rate
 if len(sys.argv)>3 and sys.argv[3]=='v3':
  raw={1:64,2:128,3:256}[cfg['grade']];req=(16000+raw-1)//raw;resp=(64000+rate-1)//rate
 by={}
 for e in events:
  assert type(e['ps']) is int and e['ps']>=0, 'invalid event time'
  assert type(e['channel']) is int and e['channel'] in (0,1), 'invalid channel'
  actions=by.setdefault((e['channel'],e['id']),{})
  assert e['action'] not in actions, 'duplicate command event'
  actions[e['action']]=e['ps']
 assert len(by)==128 and not any(e['action'].startswith('sense-') for e in events)
 for x in by.values():
  assert x['rx-arrival']-x['handoff']==req+cfg['fixed_ps'],'request accounting'
  assert x['delivered']-x['response-issue']==resp+cfg['fixed_ps'],'response accounting'
 for ch in range(2):
  ts=[x['response-issue'] for (c,_),x in by.items() if c==ch];ts.sort();assert len(ts)==64
  assert all(b-a==resp for a,b in zip(ts,ts[1:])), 'saturated serialization lane'
  assert max(x['delivered'] for (c,_),x in by.items() if c==ch)-ts[0]==64*resp+cfg['fixed_ps'], 'payload service ceiling'
 # With these two symmetric channels the return streams overlap, not one cube-wide lane.
 first=[min(x['response-issue'] for (c,_),x in by.items() if c==ch) for ch in range(2)];assert first[0]==first[1]
def audit(raw):
 cases=[]; current=None; previous=-1
 for line in raw.splitlines():
  x=json.loads(line)
  if x['kind']=='case':
   assert current is None, 'missing completion record'
   current=[x,[]]; previous=-1
  elif x['kind']=='event':
   assert current is not None, 'event outside case'
   assert x['ps']>=previous, 'trace time reversal'
   previous=x['ps'];current[1].append(x)
  elif x['kind']=='done':
   assert current is not None, 'orphan completion'
   c,e=current;check(c,e)
   assert type(x['elapsed_ps']) is int and x['elapsed_ps']==max(t['ps'] for t in e if t['action']=='delivered'), 'completion boundary'
   cases.append(current);current=None
  else:raise AssertionError('unknown record')
 assert current is None, 'truncated final case'
 keys=[(c['grade'],c['response_control'],c['fixed_ps']) for c,e in cases]
 expected={(g,c,f) for g in (1,2,3) for c in (16,32) for f in (0,100)}
 assert len(keys)==12 and set(keys)==expected, 'incomplete or duplicate matrix'
 return cases
cases=audit(r.stdout)
rows=[json.loads(x) for x in r.stdout.splitlines()]
def encode(rs):return '\n'.join(json.dumps(x) for x in rs)
mutants=[]
bad=copy.deepcopy(rows);next(x for x in bad if x['kind']=='event' and x['action']=='delivered')['ps']+=1;mutants.append(bad)
bad=copy.deepcopy(rows);next(x for x in bad if x['kind']=='done')['elapsed_ps']+=1;mutants.append(bad)
bad=copy.deepcopy(rows);i=next(i for i,x in enumerate(bad) if x['kind']=='event' and x['action']=='delivered');bad.insert(i,copy.deepcopy(bad[i]));mutants.append(bad)
mutants.append(rows[:-1])
bad=copy.deepcopy(rows);i=next(i for i,x in enumerate(bad) if x['kind']=='done');del bad[i];mutants.append(bad)
bad=copy.deepcopy(rows);i=next(i for i,x in enumerate(bad) if x['kind']=='done');bad.insert(i,copy.deepcopy(bad[i]));mutants.append(bad)
# Substitute the first complete case for the last: still 12, all locally valid.
ends=[i for i,x in enumerate(rows) if x['kind']=='done'];mutants.append(rows[:ends[-2]+1]+rows[:ends[0]+1])
bad=copy.deepcopy(rows);next(x for x in bad if x['kind']=='event')['channel']=2;mutants.append(bad)
bad=copy.deepcopy(rows);next(x for x in bad if x['kind']=='event')['ps']=-1;mutants.append(bad)
for bad in mutants:
 try:audit(encode(bad))
 except AssertionError:pass
 else:raise AssertionError('corrupted accounting accepted')
# Quantify rounding at the actual 64B command boundary; never round the parent once.
rounding=[]
for c,e in cases:
 rate={1:48,2:94,3:188}[c['grade']]
 service=64 if len(sys.argv)>3 and sys.argv[3]=='v3' else 64+c['response_control']
 per=(service*1000+rate-1)//rate
 whole=(service*64*1000+rate-1)//rate
 assert 0<=64*per-whole<64
 rounding.append(dict(grade=c['grade'],control=c['response_control'],fixed_ps=c['fixed_ps'],commands=64,payload_bytes=4096,observed_serialization_ps=64*per,round_once_ps=whole,rounding_excess_ps=64*per-whole))
(out/'verdict.json').write_text(json.dumps({'model':'payload-v3' if len(sys.argv)>3 and sys.argv[3]=='v3' else 'service-v2','cases':12,'read_commands':1536,'negative_cases':len(mutants),'checks':'PASS','scope':'transaction-level service accounting, NOT flit calibration','hardware_calibrated':False,'rounding':rounding},indent=2));print('PASS: 12 cases, 1536 read commands, 9 negative controls; completion and coverage verified')
