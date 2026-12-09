import sqlite3,json,statistics as st
from collections import defaultdict
from pathlib import Path
c=sqlite3.connect('full_scan.sqlite');names=dict(c.execute('select id,value from StringIds'));r=c.execute("select start,end from NVTX_EVENTS where text='anns'").fetchall();print('ranges',r)
a,z=r[0];intervals=[];ks=[]
for start,end,nid in c.execute('select start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL'):
 if start>=a and end<=z:intervals.append((start,end));ks.append((start,end,names[nid]))
for table in ['CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET']:
 for start,end in c.execute('select start,end from '+table):
  if start>=a and end<=z:intervals.append((start,end))
intervals.sort();union=[]
for x,y in intervals:
 if union and x<=union[-1][1]:union[-1]=(union[-1][0],max(y,union[-1][1]))
 else:union.append((x,y))
busy=sum(y-x for x,y in union);groups=defaultdict(list)
for x,y,n in ks:groups[n].append((y-x)/1e6)
api=defaultdict(list)
for x,y,n in c.execute('select start,end,nameId from CUPTI_ACTIVITY_KIND_RUNTIME'):
 if a<=x<=z:api[names[n]].append((y-x)/1e3)
trace=dict(requests=3,scope='Outer NVTX covers three complete calls plus post-timing FLOP accounting; GPU gaps are a generous removable-overhead ceiling, not launch attribution.',range_ms=(z-a)/1e6,gpu_busy_union_ms=busy/1e6,all_gpu_idle_ms=((z-a)-busy)/1e6,kernels=len(ks),kernels_per_request=len(ks)/3,top_kernels=sorted([dict(name=n,count=len(v),total_ms=sum(v),mean_ms=st.mean(v)) for n,v in groups.items()],key=lambda d:-d['total_ms'])[:10],runtime_api=[dict(name=n,count=len(v),total_us=sum(v)) for n,v in api.items()])
Path('trace_summary.json').write_text(json.dumps(trace,indent=2));print(json.dumps(trace,indent=2))
if Path('queue_results.json').exists():
 d=json.load(open('queue_results.json'));ss=[]
 for B in [1,32,128]:
  for m in sorted({r['method'] for r in d['rows']}):
   rr=[r for r in d['rows'] if r['batch']==B and r['method']==m]
   if rr:ss.append(dict(batch=B,method=m,repeats=len(rr),mean_us=st.mean(r['mean_us'] for r in rr),setup_us=[r['setup_us'] for r in rr],recall=rr[0]['recall'],agreement=min(r['agreement'] for r in rr)))
 Path('queue_summary.json').write_text(json.dumps(ss,indent=2));print(json.dumps(ss,indent=2))
