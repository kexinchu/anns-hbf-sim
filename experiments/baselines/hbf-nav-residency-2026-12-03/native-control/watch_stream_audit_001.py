import csv,json,os,socket,subprocess,time
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
p=Path(__file__).resolve().parent;log=p/'stream-audit-watch-001.jsonl';idle=0
while idle<3:
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True)
 busy=[r for r in csv.reader(s.splitlines()) if r and r[0].strip()=='GPU-474505f8-4b3d-0ba7-65de-8014425baee0'];idle=idle+1 if not busy else 0
 row=dict(time=time.time(),pid=os.getpid(),contexts=busy,idle_samples=idle)
 with log.open('a') as f:f.write(json.dumps(row)+'\n')
 print(json.dumps(row),flush=True)
 if idle<3:time.sleep(30)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
for phase in ['audit','validate','test']:
 out=p/('stream-audit-001' if phase=='audit' else ('stream-validation-001' if phase=='validate' else 'stream-test-001'))
 cmd=['/home/kec23008/miniconda3/envs/gpu-anns/bin/python','-u',str(p/'cagra_endpoint_stream_fixed.py'),phase,'--out',str(out)]
 if phase=='audit':cmd=['/home/kec23008/miniconda3/envs/gpu-anns/bin/python','-u',str(p/'audit_cagra_stream.py'),'--out',str(out)]
 if phase=='validate':cmd+=['--stream-audit',str(p/'stream-audit-001')]
 if phase=='test':cmd+=['--validation',str(p/'stream-validation-001/validation.json')]
 with (p/f'stream-{phase}-001.log').open('w') as f:
  proc=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT);print(json.dumps(dict(phase=phase,pid=proc.pid,time=time.time())),flush=True);code=proc.wait()
 print(json.dumps(dict(phase=phase,exit_code=code,time=time.time())),flush=True)
 if code:raise SystemExit(code)
