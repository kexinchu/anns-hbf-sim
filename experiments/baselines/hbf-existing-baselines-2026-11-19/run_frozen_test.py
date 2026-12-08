import json,subprocess,sys,hashlib
from pathlib import Path
import numpy as np
f=Path('frozen_selection.json'); frozen=f.read_bytes(); best=json.loads(frozen)
out={'selection_sha256':hashlib.sha256(frozen).hexdigest(),'selection':best,'results':{}}
rq=best['author_rabitq'];pq=best['cuvs_ivfpq']
assert rq and pq
phase='test32' if rq['refine32'] else 'test'
subprocess.run(['build/rabitq_driver',phase,str(rq['bits']),str(rq['mode']),str(rq['nprobe']),str(rq['batch'])],check=True)
stem=Path(f"{phase}_b{rq['bits']}/m{rq['mode']}_p{rq['nprobe']}_B{rq['batch']}")
ids=np.fromfile(stem.with_suffix('.i64'),dtype='<i8').reshape(-1,10)
gt=np.fromfile('inputs/test_gt.i64',dtype='<i8').reshape(-1,10)
recall=np.array([len(set(v)&set(g))/10 for v,g in zip(ids,gt)])
t=np.genfromtxt(stem.with_suffix('.csv'),delimiter=',',names=True)
out['results']['author_rabitq']=dict(mean_ms=float(t['wall_us'].mean()/1000),search_device_ms=float(t['device_us'].mean()/1000),recall=float(recall.mean()),good_fraction=float((recall>=.9).mean()),qualified=bool(recall.mean()>=.95 and (recall>=.9).mean()>=.9))
subprocess.run([sys.executable,'cuvs_baseline_warp.py','test',str(pq['pq_dim']),'--nprobe',str(pq['nprobe']),'--width',str(pq['width']),'--lut',pq['lut']],check=True)
out['results']['cuvs_ivfpq']=json.loads(Path(f"cuvs_test_pq{pq['pq_dim']}.json").read_text())[0]
Path('test_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
