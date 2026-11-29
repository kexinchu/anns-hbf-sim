"""Independent bytes/page enumeration and original-vector top-k through online stages."""
import json,pathlib,subprocess,sys,os
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
negative=0;cases=[]
def execute(args,raw,prefix,env=None):
 try:r=subprocess.run(args,input=raw,text=True,capture_output=True,timeout=300,env=env)
 except subprocess.TimeoutExpired as ex:
  for suffix,value in [('stdout',ex.stdout),('stderr',ex.stderr)]:
   (out/(prefix+'.timeout.'+suffix)).write_bytes(value.encode() if isinstance(value,str) else value or b'')
  (out/(prefix+'.status.json')).write_text(json.dumps(dict(host_timeout_seconds=300,valid=False)))
  raise
 (out/(prefix+'.status.json')).write_text(json.dumps(dict(exit_code=r.returncode,host_timeout_seconds=300)))
 return r

for layout,dim,size in [('u8-128',128,1),('u8-100',100,1),('f32-768',768,4)]:
 jobs=[[0,17,40,41,42,81,95],list(reversed(range(257)))];raw=''.join(' '.join(map(str,j))+'\n' for j in jobs)
 def check(rows):
  pending={};received={i:set() for i in range(2)};stages={i:{} for i in range(2)};results={};active=set();peak=0
  for r in rows:
   event=r['event']
   if event=='summary':assert r['completed']==2;continue
   j=r['job'];t=r['t']
   if event=='admit':active.add(j);peak=max(peak,len(active));assert peak<=2
   else:assert j in active
   if event=='reserve' and r['stage']=='sort':
    n=len(jobs[j]);k=min(100,n);passes=1 if n<=256 else 1+(n-256+255-k)//(256-k)
    assert r['end']-r['start']==36000*passes
   if event=='submit':assert r['id'] not in pending;assert t>=stages[j]['ingress'];pending[r['id']]=(j,r['page']);assert len(pending)<=4
   if event=='page_done':assert pending.pop(r['id'])==(j,r['page']);assert r['page'] not in received[j];received[j].add(r['page'])
   if event in ['ingress','compute','sort','egress']:stages[j][event]=t
   if event=='compute':
    expected={b//4096 for i in jobs[j] for b in range(i*dim*size,(i+1)*dim*size)}
    assert received[j]==expected
   if event=='result':
    assert j not in results and t==stages[j]['egress'] and stages[j]['compute']<=stages[j]['sort']<=t
    expected=sorted((sum((((i*7+x*3)%31)-((17*7+x*3)%31))**2 for x in range(dim)),i) for i in jobs[j])[:min(100,len(jobs[j]))]
    assert r['topk']==[list(v) for v in expected];results[j]=r['topk']
   if event=='release':assert j in results;active.remove(j)
  assert not pending and not active and len(results)==2
  return results
 r=execute([exe,'2','4','10000',layout],raw,layout)
 (out/(layout+'.input')).write_text(raw);(out/(layout+'.jsonl')).write_text(r.stdout);(out/(layout+'.stderr')).write_text(r.stderr);assert r.returncode==0,r.stderr
 rows=[json.loads(l) for l in r.stdout.splitlines()];check(rows);cases.append(dict(layout=layout,queries=2,max_candidates=257,exact=True))
 # Actual payload-path faults, not just mutations of reported timestamps.
 for fault in ['drop','wrong_page']:
  r=execute([exe,'2','4','10000',layout],raw,layout+'-'+fault,env=dict(os.environ,HAVEN_PAYLOAD_FAULT=fault))
  (out/(layout+'-'+fault+'.jsonl')).write_text(r.stdout);(out/(layout+'-'+fault+'.stderr')).write_text(r.stderr)
  if fault=='drop':assert r.returncode!=0
  else:
   assert r.returncode==0,r.stderr
   try:check([json.loads(l) for l in r.stdout.splitlines()])
   except AssertionError:pass
   else:raise AssertionError('wrong bytes were not detected')
  negative+=1
for layout,data in [('bad','1\n'),('u8-100','1 1\n')]:
 r=subprocess.run([exe,'1','1','1',layout],input=data,text=True,capture_output=True,timeout=5);assert r.returncode!=0;negative+=1
report=dict(cases=cases,negative_checks=negative,sidecar_bytes=True,wire_payload=False,performance_ready=False)
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
