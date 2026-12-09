import sys,time,json,numpy as np
name=sys.argv[1]
if name=='native':
 import native as s
 def run(q):return s.run(q,2048,1024,2)
else:
 import search as s
 def run(q):return s.run(q,L=2048 if name=='blockpq' else 128,W=8,mode=name,r=1)
q=np.load(s.P/'queries.npy');gt=np.load(s.P/'gt.npz')['ids'];run(q[:8]);rr=[]
for repeat in range(3):
 t=time.perf_counter();a,z=run(q[512:576]);outer=(time.perf_counter()-t)*1000
 z.pop('phases',None);z.pop('pages',None);z.update(outer_wall_ms=outer,outer_without_feed_ms=outer-z['feed_ms'],recall=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(a,gt[512:576])])),start=512,repeat=repeat)
 rr.append(z)
(s.P/f'endpoint_{name}.json').write_text(json.dumps(rr));print(name,{k:float(np.median([x[k] for x in rr])) for k in ['outer_wall_ms','feed_ms','outer_without_feed_ms']},flush=True)
