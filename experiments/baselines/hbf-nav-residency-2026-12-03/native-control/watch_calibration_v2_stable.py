import csv,json,os,socket,subprocess,time
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent;target='GPU-474505f8-4b3d-0ba7-65de-8014425baee0';log=P/'calibration-watch-v2-stable.jsonl'
idle=0
while True:
 p=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
 if p.returncode:raise RuntimeError(p.stderr)
 rows=list(csv.reader(p.stdout.strip().splitlines())) if p.stdout.strip() else [];busy=[r for r in rows if r and r[0].strip()==target];z=dict(time=time.time(),watcher_pid=os.getpid(),target=target,contexts=busy)
 with log.open('a') as f:f.write(json.dumps(z)+'\n')
 print(json.dumps(z),flush=True)
 idle=idle+1 if not busy else 0
 if idle>=3:break
 time.sleep(30)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
cmd=['/home/kec23008/miniconda3/envs/gpu-anns/bin/python','-u',str(P/'cagra_control_v2.py'),'calibrate','--root',str(P/'pq128-cal-v2-stable')]
with (P/'cagra-calibration-v2-stable.log').open('w') as out:
 proc=subprocess.Popen(cmd,env=env,stdout=out,stderr=subprocess.STDOUT)
 z=dict(time=time.time(),started_pid=proc.pid,command=cmd);print(json.dumps(z),flush=True)
 with log.open('a') as f:f.write(json.dumps(z)+'\n')
 code=proc.wait()
z=dict(time=time.time(),calibration_exit_code=code)
with log.open('a') as f:f.write(json.dumps(z)+'\n')
print(json.dumps(z),flush=True);raise SystemExit(code)
