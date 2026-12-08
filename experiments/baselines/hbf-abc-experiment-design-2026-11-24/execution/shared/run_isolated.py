"""Run an authorized experiment only when both GPUs are free; preserve PID samples."""
import argparse,fcntl,json,os,subprocess,threading,time
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--gpu',default='0');p.add_argument('--out',type=Path,required=True)
p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
cmd=a.command[1:] if a.command[:1]==['--'] else a.command
assert cmd
a.out.mkdir(parents=True,exist_ok=False)
lock=(Path(__file__).parent/'gpu-experiment.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def call(args):
    return subprocess.run(['nvidia-smi']+args,text=True,capture_output=True,check=True).stdout.strip()
before=call(['--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'])
(a.out/'before.txt').write_text(before)
if before:raise SystemExit('GPU compute contexts active; experiment not started')
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=a.gpu,OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',OMP_WAIT_POLICY='PASSIVE',LD_LIBRARY_PATH='/home/kec23008/miniconda3/envs/gpu-anns/lib')
done=threading.Event()
def monitor():
    with (a.out/'gpu_samples.jsonl').open('w') as f:
        while not done.is_set():
            try:
                row=dict(time_ns=time.time_ns(),apps=call(['--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits']),gpus=call(['--query-gpu=index,uuid,memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw','--format=csv,noheader,nounits']))
                f.write(json.dumps(row)+'\n');f.flush()
            except Exception as e:f.write(json.dumps(dict(error=str(e)))+'\n')
            done.wait(.5)
thread=threading.Thread(target=monitor);thread.start();start=time.time_ns()
try:
    with (a.out/'stdout.log').open('w') as log:
        child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        (a.out/'launch.json').write_text(json.dumps(dict(pid=child.pid,command=cmd,gpu=a.gpu,start_ns=start),indent=2))
        rc=child.wait()
finally:done.set();thread.join()
(a.out/'completion.json').write_text(json.dumps(dict(returncode=rc,wall_seconds=(time.time_ns()-start)/1e9,after=call(['--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'])),indent=2))
raise SystemExit(rc)
