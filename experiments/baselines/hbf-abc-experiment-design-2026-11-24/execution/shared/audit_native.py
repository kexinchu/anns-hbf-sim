import gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parent/'model'))
from hbf_model import Config
from validate_trace import validate
out={'scope':'independent output/trace/resource checks, not HBF calibration','cases':{}}
gt=np.load(p/'gt-v3/exact_l2_ids.npy')
for name in ['L3-128','P3-128','P3-quality4096','profile-endpoint']:
    root=p/'native-formal-v1'/name;cfg=json.loads((root/'config.json').read_text())
    assert hashlib.sha256((root/'source.py').read_bytes()).hexdigest()==cfg['source_sha256']
    reps=json.loads((root/'summary.json').read_text());checks=[]
    for row in reps:
        rep=row['rep'];ids=np.load(root/f'rep{rep}.ids.npy');ds=np.load(root/f'rep{rep}.dist.npy')
        start=cfg['args']['start'];count=cfg['args']['count'];assert ids.shape==(count,10)
        assert all(len(set(x))==10 for x in ids) and np.isfinite(ds).all()
        r=np.array([len(set(x)&set(y))/10 for x,y in zip(ids,gt[start:start+count])])
        assert np.array_equal(r,np.load(root/f'rep{rep}.recall.npy'))
        assert abs(float(r.mean())-row['recall'])<1e-12
        assert row['allocation_peak_bytes']<=8*1024**3
        with gzip.open(root/f'rep{rep}.first-window.events.jsonl.gz','rt') as f:events=[json.loads(x) for x in f]
        t=validate(events,Config(**row['model']['config']))
        checks.append(dict(rep=rep,recall=float(r.mean()),trace=t,peak_bytes=row['allocation_peak_bytes']))
    out['cases'][name]=checks
samples=[json.loads(x) for x in (p/'native-isolation-v1/gpu_samples.jsonl').read_text().splitlines()]
max_contexts=max(len([x for x in s.get('apps','').splitlines() if x.strip()]) for s in samples)
assert max_contexts<=1
out['sampled_isolation']=dict(samples=len(samples),maximum_compute_contexts_across_both_gpus=max_contexts,scope='finite sampled evidence, not proof against inter-sample jobs')
out['pass']=True
(p/'native-formal-v1/independent-audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
