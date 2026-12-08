import json,hashlib
import numpy as np
from runner import P
F=P/'followup';records=[];maxcache=0
for folder,pattern in [(P,'test_*.npz'),(P,'ablation_*.npz'),(F,'test_*.npz'),(F,'cal_*.npz')]:
 for p in sorted(folder.glob(pattern)):
  z=np.load(p);a=z['answers'];s=z['stats'];assert len(a)==len(s);assert (a<10000000).all();assert np.all(np.diff(np.sort(a,axis=1),axis=1)>0)
  assert (s>=0).all();assert np.all(s[:,5]==s[:,0]*4096)
  if 'nodeonly' not in p.name and 'ablation' not in p.name:
   assert np.isin(3*s[:,0]-s[:,2],[0,2]).all(),p
  maxcache=max(maxcache,float(s[:,5].max()));records.append(dict(file=str(p.relative_to(P)),queries=len(a),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
assert maxcache<=256*1024**2
m=json.loads((P/'inputs.json').read_text());h=hashlib.sha256()
with open(m['graph'],'rb') as f:
 while b:=f.read(16<<20):h.update(b)
assert h.hexdigest()==m['graph_sha256']
(F/'output_audit.json').write_text(json.dumps(dict(pass_=True,files=records,max_page_cache_bytes=maxcache,common_read_once_cache_sufficient_bytes=256*1024**2,checks=['unique valid top10 IDs','nonnegative counters','cache bytes=pages*4096','all scored page records accounted for','unchanged graph SHA256'],scope='functional model, not physical pages or GPU performance'),indent=2))
print('PASS',len(records),'files; max logical cache',maxcache)
