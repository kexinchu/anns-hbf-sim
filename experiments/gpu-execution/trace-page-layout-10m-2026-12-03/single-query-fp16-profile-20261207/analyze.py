import sqlite3,json,statistics,csv
from pathlib import Path
P=Path(__file__).resolve().parent
allrows=[]
for fname in ['dynamic','dynamic_coop']:
 if not (P/(fname+'.sqlite')).exists():continue
 db=sqlite3.connect(P/(fname+'.sqlite'))
 for name,start,end in db.execute('select text,start,end from NVTX_EVENTS where text is not null and end is not null'):
  if '_q' not in name:continue
  ks=db.execute('select start,end from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and end<=?',(start,end)).fetchall();ms=db.execute('select start,end,bytes from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=?',(start,end)).fetchall()
  intervals=sorted(ks+[(a,b) for a,b,_ in ms]);busy=0;prev=-1
  for a,b in intervals:busy+=max(0,b-max(a,prev));prev=max(prev,b)
  mode,rest=name.split('_q');qi,kind=rest.split('_',1)
  allrows.append(dict(mode=mode,qi=int(qi),kernel=kind,wall_ms=(end-start)/1e6,kernel_ms=sum(b-a for a,b in ks)/1e6,kernel_count=len(ks),median_kernel_us=statistics.median((b-a)/1e3 for a,b in ks),copy_ms=sum(b-a for a,b,_ in ms)/1e6,copy_bytes=sum(z for a,b,z in ms),gpu_busy_ms=busy/1e6,gpu_uncovered_ms=(end-start-busy)/1e6))
(P/'timeline_analysis.json').write_text(json.dumps(allrows,indent=2))
for mode in ['A','Ac','B','C']:
 for kind in sorted(set(r['kernel'] for r in allrows)):
  rows=[r for r in allrows if r['mode']==mode and r['kernel']==kind]
  if rows:print(mode,kind,{k:round(statistics.mean(r[k] for r in rows),4) for k in ['wall_ms','kernel_ms','kernel_count','median_kernel_us','copy_ms','gpu_uncovered_ms']})
