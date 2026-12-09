import json,statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
for f in sorted(p.glob('full-b*-r*.jsonl')):
 if f.stem.count('-')!=2:continue
 a=[json.loads(x) for x in f.open()]
 if not a:continue
 print(f.name,len(a))
 if len(a)==128:
  for m in range(4):
   r=[x for x in a if x['mode']==m]
   print(m,'ms',round(st.mean(x['latency_ps'] for x in r)/1e9,4),'recall',round(st.mean(x['recall'] for x in r),5),'piggy-pages',round(st.mean(x['piggyback_pages'] for x in r),2),'idle-jobs',round(st.mean(x['opportunistic_jobs'] for x in r),2),'rounds',round(st.mean(x['rounds'] for x in r),4))
