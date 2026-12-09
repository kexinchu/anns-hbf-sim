from pathlib import Path
import os,subprocess,random,json,statistics
r=Path('/home/kexin/gpu-rabitq-online-20261119');out=r/'gist_batch_boundary';out.mkdir(exist_ok=True)
e=os.environ.copy();e.update(POOL='1',DEVICE_CACHE='1',HIGH_DIM='1');e['LD_LIBRARY_PATH']=':'.join(str(p) for p in Path('/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages/nvidia').glob('*/lib'))
jobs=[(b,v,j) for j in range(3) for b in [16,64] for v in ['tile','recheck','streaming']];random.Random(506).shuffle(jobs)
for b,v,j in jobs:
 name=f'p64_b{b}_{v}_t0_r{j}';env=e.copy();env['OUT']=str(out/name)
 with open(out/(name+'.jsonl'),'w') as f,open(out/(name+'.err'),'w') as err:subprocess.run([str(r/('bench_'+v)),str(b),'64','7'],cwd='/data/gpu-rabitq-feedback-highdim',env=env,stdout=f,stderr=err,check=True)
 a=[json.loads(x) for x in (out/(name+'.jsonl')).read_text().splitlines() if x.startswith('{')];print(name,statistics.median(x['ms'] for x in a if x['repeat']>=0),a[-1]['recall'],flush=True)
