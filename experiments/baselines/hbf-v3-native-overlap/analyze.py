from pathlib import Path
from collections import defaultdict
import json,csv,numpy as np
root=Path.cwd()
def summarize(d):
 groups=defaultdict(list)
 for f in sorted(d.glob('*-*-*-*.csv')):
  sp,w,q,r=f.stem.split('-');w,q,r=map(int,(w,q,r))
  truth=np.load(d/f'{sp}{w}.truth.npy')
  for z in csv.DictReader(f.open()):
   assert list(map(int,z['answer'].split()))==truth[int(z['q'])].tolist()
   groups[sp,w,q,int(z['mode']),r].append([float(z[k]) for k in ['wall_us','kernel_us','raw','suffix','pruned','early','wasted','submitted_before_gpu_done']])
 assert len(groups)==2*2*2*8*3 and all(len(v)==128 for v in groups.values())
 ans=[]
 for w in (16,32):
  for q in (4,16):
   policies={}
   for m in [-2,-1,0,1,2,4,8,32]:
    def runs(s):return [np.array(groups[s,w,q,m,r]) for r in range(3)]
    a=runs('test');cost=[x[:,0].mean() for x in a]
    policies[m]=dict(tune_us=float(np.median([x[:,0].mean() for x in runs('tune')])),test_us=float(np.median(cost)),test_repeat_us=cost,mean=np.concatenate(a).mean(0).tolist(),overlap_submits=int(sum(x[:,-1].sum() for x in a)))
   base=min((-2,-1,0),key=lambda m:policies[m]['tune_us']);hedge=min((1,2,4,8,32),key=lambda m:policies[m]['tune_us'])
   ans.append(dict(width=w,qd=q,baseline=base,hedge=hedge,policies=policies))
 return ans
out={d.name:summarize(d) for d in [root,root/'residual']}
Path('summary.json').write_text(json.dumps(out,indent=2))
for k,rows in out.items():
 for z in rows:
  p=z['policies'];b=p[z['baseline']];h=p[z['hedge']]
  print(k,z['width'],z['qd'],z['baseline'],z['hedge'],*[round(x,2) for x in (b['test_us'],h['test_us'],h['mean'][1],h['mean'][3],h['mean'][4],h['mean'][5],h['mean'][7])])
