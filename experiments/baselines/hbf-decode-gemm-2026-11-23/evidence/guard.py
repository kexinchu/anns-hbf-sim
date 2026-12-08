import os,sys,json,time,subprocess,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--gpu',default='0');p.add_argument('--name',required=True);p.add_argument('--cwd');p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args();P=Path(__file__).resolve().parent
uuid=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader','-i',a.gpu],text=True).strip()
def clients():
 txt=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True);return [int(row.split(',')[1]) for row in txt.splitlines() if row.split(',')[0].strip()==uuid]
assert not clients(),f'GPU {a.gpu} occupied: {clients()}'
env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=a.gpu;env['NVIDIA_TF32_OVERRIDE']='0';env['OPENBLAS_NUM_THREADS']='8';env['LD_LIBRARY_PATH']='/home/kec23008/hbf-compute-read-crossover-2026-11-23/cached:/home/kec23008/miniconda3/envs/gpu-anns/lib'
start=time.time();log=(P/(a.name+'.log')).open('w');cmd=a.command[1:] if a.command[:1]==['--'] else a.command;proc=subprocess.Popen(cmd,cwd=a.cwd or P,env=env,stdout=log,stderr=subprocess.STDOUT);samples=[];invalid=False
while proc.poll() is None:
 entries=subprocess.check_output(['ps','-e','-o','pid=,ppid='],text=True);allowed={proc.pid}
 for _ in range(6):
  for row in entries.splitlines():
   pid,ppid=map(int,row.split())
   if ppid in allowed:allowed.add(pid)
 active=clients();extra=set(active)-allowed;samples.append(dict(t=time.time(),active=active,other=sorted(extra)))
 if extra:invalid=True;proc.terminate();break
 time.sleep(.5)
rc=proc.wait();log.close();r=dict(name=a.name,gpu=a.gpu,uuid=uuid,start=start,end=time.time(),command=cmd,pid=proc.pid,returncode=rc,invalid=invalid,samples=samples)
(P/(a.name+'_guard.json')).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='samples'}));sys.exit(2 if invalid else rc)
