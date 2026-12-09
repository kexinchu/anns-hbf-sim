from pathlib import Path
import json,csv,numpy as np
p=Path(__file__).resolve().parent;out=[]
def union(xs):
 r=[]
 for a,b in sorted(map(tuple,xs)):
  a,b=int(a),int(b)
  if b<=a:continue
  if r and a<=r[-1][1]:r[-1][1]=max(b,r[-1][1])
  else:r.append([a,b])
 return r
def overlap(a,b):
 i=j=0;s=0
 while i<len(a) and j<len(b):
  s+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
  if a[i][1]<b[j][1]:i+=1
  else:j+=1
 return s
for path in sorted((p/'results').glob('*_gate.npz')):
 mode,qi,name=path.stem.removesuffix('_gate').split('_',2);z=np.load(path);t=z['page_times'];st=z['stamps'];spans=[union(t[:,[i,i+1]]) for i in range(3)];r=dict(mode=mode,qi=int(qi),kernel=name,pages=len(t),resident_us=(int(st[1])-int(st[0]))/1000)
 for i,key in enumerate(['read_window','convert_window','score_commit_window']):
  delta=t[:,i+1].astype('i8')-t[:,i].astype('i8');r[key+'_median_us']=float(np.median(delta))/1000;r[key+'_union_us']=sum(b-a for a,b in spans[i])/1000
 r['read_score_window_intersection_us']=overlap(spans[0],spans[2])/1000
 out.append(r)
(p/'phase_overlap.json').write_text(json.dumps(dict(scope='detailed correctness runs, stage marker windows, not physical memory transactions or additive GPU wall costs',rows=out),indent=2))
with (p/'phase_overlap.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
print('phase traces',len(out))
