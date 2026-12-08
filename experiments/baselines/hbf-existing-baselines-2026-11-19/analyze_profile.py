import sqlite3,json,csv,collections,statistics
from pathlib import Path
c=sqlite3.connect('producer-timeline.sqlite');names=dict(c.execute('select id,value from StringIds'))
def group(n):
 for key,g in [('pqCodeDistances','pq_lut_build'),('pqScanNoPrecomputed','pq_scan'),('pass1Select','candidate_select'),('pass2Select','candidate_select'),('blockSelect','coarse_select'),('gemm','coarse_distance')]:
  if key in n:return g
 return 'other'
ks=[dict(start=s,end=e,name=names[n],group=group(names[n]),stream=stream) for s,e,n,stream in c.execute('select start,end,demangledName,streamId from CUPTI_ACTIVITY_KIND_KERNEL')]
def union(intervals):
 total=0;end=-1
 for s,e in sorted(intervals):
  total+=max(0,e-max(s,end));end=max(end,e)
 return total
st,en=c.execute("select start,end from NVTX_EVENTS where text='ivfpq_B128_R1024_p256'").fetchone()
groups={g:dict(count=sum(v['group']==g for v in ks),sum_ms=sum(v['end']-v['start'] for v in ks if v['group']==g)/1e6,union_ms=union([(v['start'],v['end']) for v in ks if v['group']==g])/1e6) for g in set(v['group'] for v in ks)}
gpu_intervals=[(v['start'],v['end']) for v in ks]+list(c.execute('select start,end from CUPTI_ACTIVITY_KIND_MEMCPY'))+list(c.execute('select start,end from CUPTI_ACTIVITY_KIND_MEMSET'))
out=dict(profiled_range_ms=(en-st)/1e6,kernel_union_ms=union([(v['start'],v['end']) for v in ks])/1e6,gpu_active_union_ms=union(gpu_intervals)/1e6,groups=groups,streams=sorted(set(v['stream'] for v in ks)),note='Group durations overlap and must not be added to wall time; CPU synchronize calls overlap GPU work. NCU capped first64 kernels, representative counters not whole search totals.')
rows=list(csv.DictReader(open('producer-counters.csv')));units=rows[0];rr=[r for r in rows if r['ID'].isdigit()]
metrics=['gpu__time_duration.sum','dram__throughput.avg.pct_of_peak_sustained_elapsed','sm__throughput.avg.pct_of_peak_sustained_elapsed','smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct','smsp__warp_issue_stalled_barrier_per_warp_active.pct','dram__bytes_read.sum','dram__bytes_write.sum','lts__t_bytes.sum']
out['counters']={g:{m:dict(mean=statistics.mean(float(r[m]) for r in rr if group(r['Kernel Name'])==g),unit=units[m]) for m in metrics if m in units} for g in set(group(r['Kernel Name']) for r in rr)}
Path('profile_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
