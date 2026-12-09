from pathlib import Path
import numpy as np,json,re,statistics
r=Path('/home/kexin/gpu-rabitq-online-20261119');out={}
for log in (r/'traces').glob('*.log'):
 m=re.match(r'(deep|gist)_b(\d+)_(\w+)',log.stem)
 if not m:continue
 dataset,bs,v=m.groups();bs=int(bs);skip=(128+bs-1)//bs;frames=[]
 for f in sorted((r/'traces').glob(log.stem+'_*.rec')):
  seq=int(f.stem.rsplit('_',1)[1])
  if seq<skip:continue
  a=np.fromfile(f,dtype=np.uint64).reshape(-1,16);a=a[a[:,0]>0]
  starts=a[:,0].astype(np.float64);ends=a[:,2].astype(np.float64)
  before=a[:,7].astype(np.uint32).view(np.float32);after=a[:,12].astype(np.uint32).view(np.float32)
  pub=a[a[:,8]>0];improved=pub[pub[:,9].astype(np.uint32).view(np.float32)<pub[:,10].astype(np.uint32).view(np.float32)]
  # Per-query first useful atomic publication, relative to first CTA start for that query.
  first=[]
  for q in np.unique(a[:,3]):
   x=a[a[:,3]==q];p=improved[improved[:,3]==q]
   if len(p):first.append(float((p[:,8].min()-x[:,0].min())/1000))
  events=sorted([(float(x),1) for x in starts]+[(float(x),-1) for x in ends]);z=mx=0
  for _,delta in events:z+=delta;mx=max(mx,z)
  frames.append({'ctas':len(a),'initial_candidates':int(a[:,5].sum()),'refined_candidates':int(a[:,6].sum()),'reads_tighter_fraction':float(np.mean(after<before)),'avg_active_ctas':float((ends-starts).sum()/(ends.max()-starts.min())),'max_active_ctas':mx,'first_useful_publication_us_median':float(np.median(first)) if first else None,'kernel_span_us':float((ends.max()-starts.min())/1000),'useful_publications':len(improved)})
 out[log.stem]={'frames':frames,'totals':{k:sum(x[k] for x in frames) for k in ['initial_candidates','refined_candidates','ctas']},'means':{k:float(np.mean([x[k] for x in frames if x[k] is not None])) for k in ['reads_tighter_fraction','avg_active_ctas','max_active_ctas','first_useful_publication_us_median','kernel_span_us']}}
(r/'trace_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
