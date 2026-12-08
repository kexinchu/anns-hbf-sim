import json,numpy as np
import native as s
s.run(s.q[:8]);rows=[]
for itop,R,w in [(1024,512,2),(2048,1024,2),(4096,2048,2)]:
 rr=[]
 for lo in range(0,512,64):
  a,z=s.run(s.q[lo:lo+64],itop,R,w);z['recall']=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(a,s.gt[lo:lo+64])]))
  z.pop('pages');rr.append(z)
 row=dict(itop=itop,R=R,width=w,recall=float(np.mean([x['recall'] for x in rr])),gpu_bytes=max(x['gpu_bytes'] for x in rr),records=rr);rows.append(row);(s.P/'native_validate512.json').write_text(json.dumps(rows));print({k:v for k,v in row.items() if k!='records'},flush=True)
