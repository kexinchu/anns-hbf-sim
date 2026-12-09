from pathlib import Path
import json
import numpy as np
P=Path(__file__).resolve().parent/'specialized';rows=[]
def canonical(p):
 z=np.load(p);out=[]
 for a in z['trace']:
  np0,nn,nt,nb=map(int,a[:4]);out.append(dict(parents=a[16:16+np0].tolist(),nav=sorted(a[32:32+nn].tolist()),tasks=sorted(a[4128:4128+nt].tolist()),best=a[5152:5152+nb].tolist()))
 return out
for mode in ['A','Ac','B','C']:
 for qi in range(8):
  ref=canonical(P/'results'/f'{mode}_{qi}_ffma_gate.npz')
  for name in ['mma','split2','split4','candidate2']:
   got=canonical(P/'results'/f'{mode}_{qi}_{name}_gate.npz');rows.append(dict(mode=mode,qi=qi,path=name,canonical_trace_equal=got==ref))
(P/'trace_audit.json').write_text(json.dumps(dict(comparisons=128,matching=sum(r['canonical_trace_equal'] for r in rows),rows=rows),indent=2));print('canonical trace matches',sum(r['canonical_trace_equal'] for r in rows),'/',len(rows))
