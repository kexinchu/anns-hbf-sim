import csv,json,socket,subprocess,time
assert socket.gethostname().split('.')[0]=='cloudsys02'
target='GPU-474505f8-4b3d-0ba7-65de-8014425baee0'
while True:
 p=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True,capture_output=True,timeout=15)
 if p.returncode:
  print(json.dumps(dict(time=time.time(),error=p.stderr)),flush=True)
 else:
  rows=[r for r in csv.reader(p.stdout.splitlines()) if r and r[0].strip()==target]
  print(json.dumps(dict(time=time.time(),contexts=rows)),flush=True)
  if not rows:print('TARGET_GPU_CONTEXTS_EMPTY; RECHECK_BEFORE_LAUNCH',flush=True);break
 time.sleep(30)
