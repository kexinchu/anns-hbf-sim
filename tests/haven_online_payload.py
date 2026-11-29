"""Independent bytes/page enumeration and original-vector top-k through online stages."""
import json,pathlib,subprocess,sys,os
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
from haven_payload_oracle import audit
(out/'verdict.json').write_text(json.dumps(dict(valid=False,state='running',performance_ready=False))+'\n')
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
 def check(rows):return audit(rows,jobs,dim,size)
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
report=dict(valid=True,cases=cases,negative_checks=negative,sidecar_bytes=True,wire_payload=False,performance_ready=False)
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
