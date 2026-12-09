"""Fixed-L layout-only control; not chosen using test scores."""
import json,time
import numpy as np
from runner import P,Engine,summary
m=json.loads((P/'inputs.json').read_text());n=m['N'];d=m['D']
x=np.memmap(m['base'],dtype='f4',mode='r',shape=(25_000_000,d))[:n]
g=np.memmap(m['graph'],dtype='u4',mode='r',shape=(n,64))
e=Engine(x,g);q=np.load(P/'test.npy');gt=np.load(P/'gt.npz')['ids'][512:]
rows=[];ref=None
for name in ('original','graph_bnp','train_paths'):
 z=np.load(P/f'layout_{name}.npz');layout=(z['perm'],z['inv'],3)
 a,s,_,elapsed=e.run(q,layout,L=128,extra=False)
 if ref is None:ref=a
 else:assert np.array_equal(ref,a),'logical path changed with page mates disabled'
 np.savez(P/f'ablation_{name}_L128.npz',answers=a,stats=s)
 rows.append(dict(layout=name,L=128,**summary(a,s,gt,elapsed)))
 print(json.dumps(rows[-1]),flush=True)
(P/'ablation.json').write_text(json.dumps(dict(test_queries=len(q),all_ordered_answers_identical=True,scope='fixedL128,node-only,no test tuning',rows=rows),indent=2))
