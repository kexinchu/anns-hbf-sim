from pathlib import Path
import subprocess,os,time
r=Path('/home/kexin/gpu-rabitq-online-20261119')
while not (r/'bench_trace_streaming').exists():time.sleep(2)
# Require an idle device before final, uninstrumented, serialized sweeps.
p=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,capture_output=True,check=True)
if p.stdout.strip():raise RuntimeError('GPU occupied: '+p.stdout)
old=r/'gist_matrix_calibrate'
if old.exists():old.rename(r/'gist_matrix_calibrate_screen')
for mode in ['calibrate','evaluate']:
 with open(r/('gist_matrix_'+mode+'.log'),'w') as out:subprocess.run(['python3',str(r/'matrix.py'),'gist',mode,'64'],stdout=out,stderr=subprocess.STDOUT,check=True)
print('CLEAN_GIST_DONE',flush=True)
e=os.environ.copy();e.update(POOL='1',DEVICE_CACHE='1',STAGES='1',LIMIT='128')
e['LD_LIBRARY_PATH']=':'.join(str(p) for p in Path('/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages/nvidia').glob('*/lib'))
out=r/'traces';out.mkdir(exist_ok=True)
for dataset in ['deep','gist']:
 cwd=r if dataset=='deep' else Path('/data/gpu-rabitq-feedback-highdim')
 for b in [32,128]:
  for v in ['tile','recheck','streaming']:
   env=e.copy();name=f'{dataset}_b{b}_{v}';env['TRACE_PATH']=str(out/name);env['OUT']=str(out/name)
   if dataset=='gist':env['HIGH_DIM']='1'
   with open(out/(name+'.log'),'w') as f:subprocess.run([str(r/('bench_trace_'+v)),str(b),'64','1'],cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
print('TRACE_DONE',flush=True)
subprocess.run(['python3',str(r/'summarize.py')],stdout=open(r/'summary.log','w'),check=True)
