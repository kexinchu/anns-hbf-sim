import subprocess,os,time,json,sys
from pathlib import Path
UUID='GPU-474505f8-4b3d-0ba7-65de-8014425baee0'
def gpu_pids():
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 return [int(x.split(',')[1]) for x in s.splitlines() if x.split(',')[0].strip()==UUID]
if gpu_pids():raise SystemExit('GPU1 occupied; refusing measurement')
env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID)
p=subprocess.Popen(sys.argv[1:],env=env)
with Path('guard.jsonl').open('a') as f:
 while p.poll() is None:
  foreign=[pid for pid in gpu_pids() if pid!=p.pid];f.write(json.dumps(dict(time=time.time(),pid=p.pid,foreign=foreign))+'\n');f.flush()
  if foreign:p.terminate();raise SystemExit('GPU contention; own measurement terminated')
  time.sleep(.5)
sys.exit(p.returncode)
