from pathlib import Path
import numpy as np,json,hashlib,sys,time
D=Path(__file__).resolve().parent;P=D.parent;m=json.loads((P/'inputs.json').read_text());T=time.monotonic()
def sha(p,limit=None):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  while limit is None or limit>0:
   b=f.read(16<<20 if limit is None else min(16<<20,limit))
   if not b:break
   h.update(b)
   if limit is not None:limit-=len(b)
 return h.hexdigest()
assert sha(m['graph'])==m['graph_sha256'];expected=json.loads((P/'independent_gt.json').read_text())['base_first10M_sha256'];assert sha(m['base'],10000000*200*4)==expected
out=dict(graph_unchanged=True,base_unchanged=True,layouts={},files=[])
local=np.load(D/'layout_local.npz')['perm'];rule=np.load(D/'layout_rule.npz')['perm'];out['changed_positions']=int((local!=rule).sum());out['changed_page_ids']=int(np.unique(np.flatnonzero(local!=rule)//3).size)
for name in ['local','rule']:
 z=np.load(D/f'layout_{name}.npz');assert np.array_equal(z['inv'][z['perm']],np.arange(10000000,dtype='u4'));out['layouts'][name]=sha(D/f'layout_{name}.npz')
for f in sorted(D.glob('eval_*_L*.npz')):
 z=np.load(f);a=z['answers'];s=z['stats'];assert (a<10000000).all() and (np.diff(np.sort(a,axis=1),axis=1)>0).all();assert np.isfinite(s).all() and (s>=0).all();assert (s[:,5]==s[:,0]*4096).all();assert np.isin(3*s[:,0]-s[:,2],[0,2]).all();out['files'].append(dict(name=f.name,sha256=sha(f)))
assert len(out['files'])==64
import ast
fn=next(node for node in ast.parse((D/'build.py').read_text()).body if isinstance(node,ast.FunctionDef) and node.name=='ref')
source=ast.unparse(fn).replace('for a in range(n):','for a in range(n):\n        if len(p)>=192: break')
ns={'np':np};exec(source,ns)
x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,200))[:10000000];g=np.memmap(m['graph'],'u4',mode='r',shape=(10000000,64))
for mode,name in [(0,'local'),(1,'rule')]:assert np.array_equal(ns['ref'](x,g,mode),np.load(D/f'layout_{name}.npz')['perm'][:192])
out['real_graph_independent_prefix_pages_per_layout']=64
out['source_sha256']={f.name:sha(f) for pattern in ['*.py','*.cpp','*.so','PROTOCOL.md'] for f in D.glob(pattern)};out['seconds']=time.monotonic()-T;out['artifact_bytes']=sum(f.stat().st_size for f in D.iterdir() if f.is_file());(D/'audit.json').write_text(json.dumps(out,indent=2));print('AUDIT PASS',len(out['files']))
