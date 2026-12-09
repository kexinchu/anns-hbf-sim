from pathlib import Path
import json,numpy as np
p=Path(__file__).resolve().parent;out=[]
for mode in ['A','Ac','B','C']:
 for qi in range(8):
  ref=np.load(p/'results'/f'{mode}_{qi}_ffma_gate.npz')['trace']
  for name in ['split4','page_batch_ffma','page_batch_tc','page_flow_ffma','page_flow_tc']:
   got=np.load(p/'results'/f'{mode}_{qi}_{name}_gate.npz')['trace'];diff=[]
   if len(ref)!=len(got):diff.append(dict(field='round_count'))
   for i,(a,b) in enumerate(zip(ref,got)):
    for key,start,index in [('parents',16,0),('nav',32,1),('tasks',4128,2),('best',5152,3)]:
     x=a[start:start+int(a[index])];y=b[start:start+int(b[index])]
     if key in ['nav','tasks']:x=np.sort(x);y=np.sort(y)
     if not np.array_equal(x,y):diff.append(dict(round=i,field=key,same_set=set(x)==set(y)))
   out.append(dict(mode=mode,qi=qi,kernel=name,differences=diff))
(p/'trace_audit.json').write_text(json.dumps(out,indent=2));print('identical traces',sum(not a['differences'] for a in out),'/',len(out));print([a for a in out if a['differences']][:8])
