import argparse,subprocess,sys,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--index',required=True);p.add_argument('--gt',required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
for mode in ('P3','L3'):
 cmd=[sys.executable,'-u',str(Path(__file__).with_name('native_formal.py')),'--out',str(a.out/mode),'--index',a.index,'--gt',a.gt,'--start','4608','--count','128','--repeats','3','--nprobe','1408','--r','2048','--mode',mode]
 with (a.out/f'{mode}.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
 print('NATIVE_FORMAL_COMPLETE',mode,flush=True)
(a.out/'complete.json').write_text(json.dumps(dict(complete=True,scope='Resident native IVFPQ codes; actual GPU candidates -> serial raw read model -> actual FP32 refinement; 128 evaluation queries, three repetitions each L3/P3.')))
