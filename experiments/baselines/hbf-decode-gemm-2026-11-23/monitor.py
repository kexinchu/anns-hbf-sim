import os,time,subprocess,json
from pathlib import Path
P=Path(__file__).resolve().parent;(P/'monitor.pid').write_text(str(os.getpid()))
with (P/'gpu_monitor.jsonl').open('a',buffering=1) as f:
 while True:
  r=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True)
  f.write(json.dumps(dict(unix=time.time(),returncode=r.returncode,processes=r.stdout.strip()))+'\n');time.sleep(.5)
