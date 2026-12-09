import csv,json,os,socket,subprocess,time
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
p=Path(__file__).resolve().parent;log=p/'stream-isolated-watch-001.jsonl';idle=0
while idle<3:
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True)
 busy=[r for r in csv.reader(s.splitlines()) if r and r[0].strip()=='GPU-474505f8-4b3d-0ba7-65de-8014425baee0'];idle=idle+1 if not busy else 0
 row=dict(time=time.time(),pid=os.getpid(),contexts=busy,idle_samples=idle)
 with log.open('a') as f:f.write(json.dumps(row)+'\n')
 print(json.dumps(row),flush=True)
 if idle<3:time.sleep(30)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
cmd=['/home/kec23008/miniconda3/envs/gpu-anns/bin/python','-X','faulthandler','-u',str(p/'audit_cagra_stream_isolated.py'),'--mode','explicit_nonzero','--out',str(p/'stream-isolated-001')]
with (p/'stream-isolated-001.log').open('w') as f:
 proc=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT);print('PID',proc.pid,flush=True);code=proc.wait()
print('EXIT',code,flush=True);raise SystemExit(code)
