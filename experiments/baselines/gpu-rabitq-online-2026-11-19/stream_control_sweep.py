from pathlib import Path
import os,time,subprocess,json,random,statistics
r=Path('/home/kexin/gpu-rabitq-online-20261119')
while not (r/'bench_stream_control').exists():time.sleep(2)
p=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
if p.stdout.strip():raise RuntimeError(p.stdout)
e=os.environ.copy();e.update(POOL='1',HIGH_DIM='1',DEVICE_CACHE='1');e['LD_LIBRARY_PATH']=':'.join(str(p) for p in Path('/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages/nvidia').glob('*/lib'))
out=r/'stream_control';out.mkdir(exist_ok=True);jobs=[(m,j) for j in range(3) for m in [0,1,2]];random.Random(120).shuffle(jobs);results=[]
for mode,j in jobs:
 name=f'm{mode}_r{j}';env=e.copy();env.update(STREAM_MODE=str(mode),OUT=str(out/name))
 with open(out/(name+'.jsonl'),'w') as f,open(out/(name+'.err'),'w') as err:subprocess.run([str(r/'bench_stream_control'),'32','64','7'],cwd='/data/gpu-rabitq-feedback-highdim',env=env,stdout=f,stderr=err,check=True)
 a=[json.loads(x) for x in (out/(name+'.jsonl')).read_text().splitlines() if x.startswith('{')];a=[x for x in a if x['repeat']>=0];v={'mode':mode,'process':j,'median_ms':statistics.median(x['ms'] for x in a),'recall_min':min(x['recall'] for x in a),'recall_max':max(x['recall'] for x in a)};results.append(v);print(v,flush=True)
(r/'stream_control_results.json').write_text(json.dumps(results,indent=2));print('STREAM_CONTROL_DONE',flush=True)
