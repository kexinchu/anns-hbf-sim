"""Actual CUDA/NVTX first-window profiles, FUNCTIONAL supply (no Python model idle)."""
import argparse,json,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--runtime',type=Path,required=True);p.add_argument('--export',type=Path,required=True);p.add_argument('--gt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);f=json.loads((a.runtime/'frozen.json').read_text());env=os.environ.copy();env['ANN_CUDA_PROFILE']='1'
for kind in ('A','B','C'):
 prefix=a.out/f'{kind}-profile';cmd=['/usr/local/bin/nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none','--capture-range=cudaProfilerApi','--capture-range-end=stop','--output',str(prefix),sys.executable,'-u',str(a.runtime/'ivf'/'run_formal.py'),'--export',str(a.export),'--out',str(a.out/f'{kind}-endpoint'),'--kind',kind,'--mode','FUNCTIONAL','--start','4608','--count','32','--repeats','1','--gt',str(a.gt),'--r',str(f[kind]['R'])]
 for key,value in f[kind]['params'].items():cmd+=['--'+key.replace('_','-'),str(value)]
 with (a.out/f'{kind}.log').open('w') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 subprocess.run(['/usr/local/bin/nsys','export','--type','sqlite','--output',str(prefix)+'.sqlite',str(prefix)+'.nsys-rep'],check=True)
 print('PROFILE_CASE_COMPLETE',kind,flush=True)
(a.out/'complete.json').write_text(json.dumps(dict(complete=True,scope='First actual eval32 GPU/CUDA API/NVTX activities under FUNCTIONAL supply; no Python-model execution gaps. Warmup tune0:32 excluded and payload caches cleared. Not HBF timeline or ordinary performance.'),indent=2))
