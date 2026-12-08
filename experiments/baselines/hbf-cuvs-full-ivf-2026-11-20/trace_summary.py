import sqlite3,json,collections
from pathlib import Path
P=Path('/home/kec23008/hbf-cuvs-full-ivf-2026-11-20');c=sqlite3.connect(P/'full_vs_composed.sqlite');c.row_factory=sqlite3.Row
strings=dict(c.execute('select id,value from StringIds'));ranges=[]
for r in c.execute('select * from NVTX_EVENTS'):
 n=r['text'] or strings.get(r['textId'],'')
 if (n.startswith('composed_B2048_') or n.startswith('cuvs_full_B2048_')) and r['end']:ranges.append(dict(r,name=n))
summary=[];events=[]
for nr,r in enumerate(ranges):
 ks=[dict(k) for k in c.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and end<=?',(r['start'],r['end']))];agg=collections.defaultdict(lambda:dict(ms=0,count=0))
 for k in ks:
  name=strings[k['demangledName']];agg[name]['ms']+=(k['end']-k['start'])/1e6;agg[name]['count']+=1
  events.append(dict(name=name,ph='X',ts=k['start']/1000,dur=(k['end']-k['start'])/1000,pid=1,tid=k['streamId'],args={'endpoint':r['name'],'grid':[k['gridX'],k['gridY'],k['gridZ']],'block':[k['blockX'],k['blockY'],k['blockZ']]}))
 events.append(dict(name=r['name'],ph='X',ts=r['start']/1000,dur=(r['end']-r['start'])/1000,pid=2,tid=0))
 summary.append(dict(name=r['name'],wall_ms=(r['end']-r['start'])/1e6,kernels=sorted([dict(name=n,**a) for n,a in agg.items()],key=lambda a:-a['ms'])))
(P/'trace_summary.json').write_text(json.dumps(summary,indent=2));(P/'full_vs_composed.trace.json').write_text(json.dumps(dict(traceEvents=events),separators=(',',':')))
for r in summary:
 print(r['name'],r['wall_ms'])
 for k in r['kernels'][:6]:print(k['ms'],k['count'],k['name'][:240])
