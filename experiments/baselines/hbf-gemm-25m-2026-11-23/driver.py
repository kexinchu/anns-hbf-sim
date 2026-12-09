import os,time,json,socket,subprocess
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent;PY='/home/kec23008/miniconda3/envs/gpu-anns/bin/python';target='GPU-474505f8-4b3d-0ba7-65de-8014425baee0'
def phase(x):
 (P/'driver_status.json').write_text(json.dumps(dict(phase=x,time=time.time())));print(x,flush=True)
def free():
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 return not any(l.split(',')[0].strip()==target for l in s.splitlines() if ',' in l)
phase('waiting_for_official_25M_download')
while not (P/'data_source.json').exists():time.sleep(10)
for script,log,done in [('prepare.py','prepare.log','prepare_complete.json'),('benchmark.py','benchmark.log','complete.json')]:
 if (P/done).exists():continue
 phase('waiting_for_free_A6000_before_'+script)
 while not free():time.sleep(10)
 phase('running_'+script)
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='1',NVIDIA_TF32_OVERRIDE='0',OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8')
 with (P/log).open('w') as f:code=subprocess.call([PY,str(P/script)],env=env,stdout=f,stderr=subprocess.STDOUT)
 if code:phase('failed_'+script);raise SystemExit(code)
phase('GPU_COMPLETE')
