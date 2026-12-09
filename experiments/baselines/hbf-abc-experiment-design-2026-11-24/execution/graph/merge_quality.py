import argparse,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--parts',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    records=[(json.loads((d/'summary.json').read_text()),d) for d in a.parts]
    records.sort(key=lambda x:x[0]['config']['offset']);start=records[0][0]['config']['offset'];end=start
    answers=[];distances=[];metrics=[]
    for s,d in records:
        assert s['config']['offset']==end and s['completed']==s['config']['count']
        for key in ('org','beam','width','rerank','local_steps'):
            assert s['config'][key]==records[0][0]['config'][key]
        aa=np.load(d/'answers.npy');dd=np.load(d/'distances.npy');assert len(aa)==s['completed']
        answers.append(aa);distances.append(dd);metrics.extend(s['metrics']);end+=len(aa)
    a.out.mkdir(parents=True,exist_ok=False)
    np.save(a.out/'answers.npy',np.concatenate(answers));np.save(a.out/'distances.npy',np.concatenate(distances))
    recalls=np.array([m['recall'] for m in metrics]);rng=np.random.default_rng(20261124)
    boots=np.array([rng.choice(recalls,len(recalls),replace=True).mean() for _ in range(5000)])
    cfg=dict(records[0][0]['config']);cfg.update(offset=start,count=end-start,out=str(a.out))
    summary=dict(config=cfg,completed=end-start,recall_at_10=float(recalls.mean()),
        bootstrap_mean_recall_ci95=np.quantile(boots,[.025,.975]).tolist(),actual_gpu_measurement=False,
        full_corpus=True,hbf_measurement=False,metrics=metrics,
        scope='frozen-config CPU functional quality over 4096 real held-out queries, not GPU timing or HBF measurement',
        source_parts=[str(d) for s,d in records])
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='metrics'}))

if __name__=='__main__':main()
