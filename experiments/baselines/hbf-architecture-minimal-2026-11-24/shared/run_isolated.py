"""Rerun frozen endpoints; retain time-stamped GPU PID samples without command arguments."""
import subprocess,os,time,json,threading
from pathlib import Path
p=Path(__file__).resolve().parent
script=(p/'run_final_verified.py').read_text().replace("'verified_","'isolated_").replace("'verified_'+","'isolated_'+").replace("'profile_","'isolated_profile_")
(p/'run_isolated_jobs.py').write_text(script)
done=threading.Event()
def monitor():
    with (p/'isolated_gpu_samples.jsonl').open('w') as f:
        while not done.is_set():
            t=time.time_ns()
            a=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True,capture_output=True)
            g=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,capture_output=True)
            parents={}
            for line in a.stdout.splitlines():
                try:
                    pid=line.split(',')[1].strip();st=Path('/proc/'+pid+'/status').read_text();parents[pid]=[x for x in st.splitlines() if x.startswith(('Name:','PPid:'))]
                except (IndexError,OSError):pass
            f.write(json.dumps(dict(time_ns=t,apps=a.stdout.strip(),gpus=g.stdout.strip(),parents=parents))+'\n');f.flush();done.wait(.2)
a=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,capture_output=True,check=True)
assert not a.stdout.strip(),'GPU processes already active; do not start'
th=threading.Thread(target=monitor);th.start()
try:
    with (p/'isolated_suite.log').open('w') as f:
        proc=subprocess.Popen(['/home/kec23008/miniconda3/envs/gpu-anns/bin/python',str(p/'run_isolated_jobs.py')],stdout=f,stderr=subprocess.STDOUT)
        (p/'isolated_orchestrator.json').write_text(json.dumps(dict(pid=proc.pid,start_ns=time.time_ns())))
        rc=proc.wait()
finally:done.set();th.join()
raise SystemExit(rc)
