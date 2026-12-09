"""Remote authorized GPU command with fresh-idle and foreign-context guard."""
import argparse,json,os,signal,socket,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--log',required=True);p.add_argument('cmd',nargs=argparse.REMAINDER);a=p.parse_args()
assert socket.gethostname().split('.')[0]=='cloudsys01' and a.cmd
uuid=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
def foreign(allowed):
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 return [x for x in rows if x.split(',')[0].strip()==uuid and int(x.split(',')[1]) not in allowed]
for _ in range(30):
 assert not foreign(set()),'Foreign context during fresh guard'
 time.sleep(2)
env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu));log=Path(a.log)
with log.open('x') as f:
 process=subprocess.Popen(a.cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 reason=None
 try:
  while process.poll() is None:
   time.sleep(2)
   seen=foreign({process.pid})
   if seen:reason=seen;os.killpg(process.pid,signal.SIGTERM);process.wait();break
 except BaseException:
  if process.poll() is None:os.killpg(process.pid,signal.SIGTERM);process.wait()
  raise
code=process.wait();log.with_suffix(log.suffix+'.exit.json').write_text(json.dumps(dict(returncode=code,foreign=reason,command=a.cmd)))
raise SystemExit(code if reason is None else 72)
