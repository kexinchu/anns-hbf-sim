"""Run a frozen family protocol. No adaptation to evaluation quality."""
import argparse,json,subprocess,sys,os,random
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--frozen',type=Path,required=True);p.add_argument('--export',type=Path,required=True);p.add_argument('--gt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--phase',choices=['quality4096','closed128','profile32'],required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);f=json.loads(a.frozen.read_text());root=Path(__file__).parent
jobs=[]
for kind in ('A','B','C','C-fixed'):
 if kind=='C-fixed':params={'nprobe':f['C']['params']['max_probes']}
 else:params=f[kind]['params']
 for mode in (('L3','P3') if a.phase=='closed128' else ('FUNCTIONAL',)):
  jobs.append((kind,mode,params))
if a.phase=='closed128':random.Random(20261124).shuffle(jobs)
for kind,mode,params in jobs:
 out=a.out/f'{kind}-{mode}';cmd=[sys.executable,'-u',str(root/'run_formal.py'),'--export',str(a.export),'--out',str(out),'--kind',kind,'--mode',mode,'--start','4608','--count',('4096' if a.phase=='quality4096' else '128' if a.phase=='closed128' else '32'),'--repeats',('3' if a.phase=='closed128' and kind!='C-fixed' else '1'),'--gt',str(a.gt),'--r',str(f['C' if kind=='C-fixed' else kind]['R'])]
 for key,value in params.items():cmd+=['--'+key.replace('_','-'),str(value)]
 if a.phase=='closed128':cmd+=['--trace-first']
 env=os.environ.copy()
 if a.phase=='profile32':env['ANN_CUDA_PROFILE']='1'
 with (a.out/f'{kind}-{mode}.log').open('w') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 print('FROZEN_CASE_COMPLETE',kind,mode,flush=True)
(a.out/'complete.json').write_text(json.dumps(dict(complete=True,phase=a.phase,jobs=[dict(kind=k,mode=m,params=x) for k,m,x in jobs],frozen=f),indent=2))
