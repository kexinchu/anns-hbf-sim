"""Freeze a priori capacity threshold, then test both sides on actual device path."""
import copy,json,pathlib,subprocess,sys,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts'))
from link_backpressure_reference import check
out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
statuses=[]
# Each fixture constructs fresh drivers/queues. Isolate its HOST execution budget;
# never change simulated time, offered load, or the independent acceptance rule.
with (out/'trace.jsonl').open('w') as combined,(out/'stderr.txt').open('w') as errors:
 for case_id in range(12):
  started=time.monotonic()
  with (out/f'case-{case_id}.jsonl').open('w') as stdout,(out/f'case-{case_id}.stderr').open('w') as stderr:
   try:
    r=subprocess.run([sys.argv[1],str(case_id)],stdout=stdout,stderr=stderr,timeout=90)
    status={'case':case_id,'returncode':r.returncode,'timed_out':False}
   except subprocess.TimeoutExpired:
    status={'case':case_id,'returncode':None,'timed_out':True}
  status['host_seconds']=time.monotonic()-started;statuses.append(status)
  (out/'execution.json').write_text(json.dumps(statuses,indent=2)+'\n')
  combined.write((out/f'case-{case_id}.jsonl').read_text());combined.flush()
  errors.write((out/f'case-{case_id}.stderr').read_text());errors.flush()
  assert not status['timed_out'] and status['returncode']==0,status
cases=[];current=None
for line in (out/'trace.jsonl').read_text().splitlines():
 x=json.loads(line)
 if x['kind']=='case':
  assert current is None;current=[x,[]]
 elif x['kind']=='event':
  assert current is not None;current[1].append(x)
 elif x['kind']=='done':
  assert current is not None;cases.append((*current,x));current=None
 else:raise AssertionError('unknown record')
assert current is None and len(cases)==12
keys=set();results=[];streams={};negative=0
for cfg,events,done in cases:
 serial=681 if cfg['v3'] else 852
 fixed=cfg['fixed_ps'];threshold=1+(fixed+serial-1)//serial
 key=(cfg['v3'],fixed,cfg['slots']);assert key not in keys;keys.add(key)
 result=check(cfg,events,done,512);results.append(result)
 assert cfg['slots'] in (threshold-1,threshold,threshold+1)
 assert (result['aggregate_idle_ps']==0)==(cfg['slots']>=threshold), 'wrong predicted saturation boundary'
 streams[key]=[(e['action'],e['channel'],e['id'],e['ps']) for e in events if e['action'] in ('response-issue','delivered')]
 # Exact threshold and upper neighbor must have identical output service traces.
 # Ready times may differ: larger capacity permits earlier resource reservations.
 bad=copy.deepcopy(events)
 k=next((e['channel'],e['id']) for e in reversed(bad) if e['action']=='response-issue')
 for e in bad:
  if (e['channel'],e['id'])==k and e['action'] in ('response-issue','delivered'):e['ps']+=1
 try:check(cfg,bad,done,512)
 except AssertionError:negative+=1
 else:raise AssertionError('idle bubble accepted')
comparisons=[]
for v in (0,1):
 serial=681 if v else 852
 for f in (10000,100000):
  k=1+(f+serial-1)//serial
  assert streams[v,f,k]==streams[v,f,k+1], 'extra capacity changes saturated output'
  assert streams[v,f,k-1]!=streams[v,f,k], 'below threshold has no effect'
  comparisons.append(dict(v3=v,fixed_ps=f,threshold_slots=k,upper_neighbor_output_identical=True))
assert keys=={(v,f,1+(f+(681 if v else 852)-1)//(681 if v else 852)+d) for v in (0,1) for f in (10000,100000) for d in (-1,0,1)}
assert negative==12
(out/'verdict.json').write_text(json.dumps(dict(cases=results,boundaries=comparisons,negative_cases=negative,hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False),indent=2)+'\n')
print('PASS: 12 cases / 12288 commands; four predicted capacity boundaries; 12 negatives')
