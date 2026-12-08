import numpy as np,json,sys
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else 'traces')
res=[]
for m in sorted(p.glob('*.meta')):
 grid,cap,nq,probes,mode=map(int,m.read_text().split());r=np.fromfile(m.with_suffix('.rec'),dtype=np.uint64).reshape(grid,24);lbs=np.memmap(m.with_suffix('.lbs'),dtype='float32',mode='r',shape=(grid,cap));r=r[r[:,0]>0] if False else r
 valid=r[:,0]>0
 f=lambda col:r[:,col].astype(np.uint32).view(np.float32)
 old,fresh,new,prev=map(f,[13,14,15,16]); pub=(r[:,8]>0)&(new<prev)
 n=int(r[:,11].sum());kept=int(r[:,12].sum())
 def pct(x):return dict(median=float(np.median(x)),p95=float(np.quantile(x,.95)),max=float(np.max(x))) if len(x) else {}
 # bounds against only other publications fully completed before snapshot began:
 # never count later threshold as presently available.
 known=0;future=0;delay=[];bounded=0
 for q in range(nq):
  qi=np.where(valid&(r[:,9]==q))[0]; pi=qi[pub[qi]]
  for b in qi:
   nc=int(r[b,11]);lb=lbs[b,:nc]
   prior=pi[r[pi,8]<r[b,1]]
   if len(prior):
    best=np.min(new[prior]);known+=int(np.sum(lb>=best));
    useful=prior[new[prior]<old[b]]
    if len(useful):delay.append((int(r[b,2])-int(r[useful,8].min()))/1000)
   if len(pi):future+=int(np.sum(lb>=np.min(new[pi])))
 # all values in us, globaltimer ns. Publication bracket upper bound, not exact atomic latency.
 mask=pub&(r[:,6]>0)
 o=dict(file=m.stem,nq=nq,mode=mode,blocks=int(valid.sum()),candidates=n,prunable_by_fresh_read=n-kept,prunable_by_prior_completed_publications=known,prunable_by_final_published_threshold=future,successful_publications=int(pub.sum()),filter_us=pct((r[valid,1]-r[valid,0])/1000),production_to_publish_us=pct((r[mask,8]-r[mask,6])/1000),atomic_bracket_us=pct((r[mask,8]-r[mask,7])/1000),ip2done_to_threshold_us=pct((r[mask,6]-r[mask,4])/1000),publication_to_snapshot_age_us=pct(np.array(delay)),trace_order_valid=bool(np.all(r[valid,0]<=r[valid,1]) and np.all(r[valid,1]<=r[valid,2])))
 res.append(o)
print(json.dumps(res,indent=2));Path('trace_summary.json').write_text(json.dumps(res,indent=2))
