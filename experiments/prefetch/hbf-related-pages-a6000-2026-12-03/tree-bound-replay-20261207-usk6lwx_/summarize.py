import json,statistics
from pathlib import Path
p=Path(__file__).resolve().parent
out={}
for B in (1,8):
 rows=[json.loads(x) for x in (p/f'full-b{B}.jsonl').read_text().splitlines()]
 stats={}
 for mode in (0,13,14,15):
  a=[r for r in rows if r['mode']==mode];assert len(a)==32
  times=sorted(r['latency_ps']/1e9 for r in a)
  d={'n':len(a),'mean_ms':statistics.mean(times),'median_ms':statistics.median(times),'p95_nearest_rank_ms':times[30]}
  for k in ('recall','pages','demand_pages','ideal_hits','pref_reads','rounds','checkpoints_fired','ready_hits','inflight_hits','rejected','score_ps','merge_ps','control_ps'):
   d[k]=statistics.mean(r[k] for r in a)
  stats[str(mode)]=d
 for d in stats.values():
  d['speedup']=stats['0']['mean_ms']/d['mean_ms'];d['latency_reduction_percent']=100*(1-d['mean_ms']/stats['0']['mean_ms'])
 out[str(B)]=stats
(p/'SUMMARY.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
