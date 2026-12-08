import csv,json,glob,re,sqlite3
from pathlib import Path
import numpy as np
groups={};allrows=[]
for f in sorted(glob.glob('paired_*.csv')):
    rows=list(csv.DictReader(open(f)));a=lambda k:np.array([float(x[k]) for x in rows]);key=re.sub(r'_r\d+\.csv$','',f)
    r=dict(rep=int(re.search(r'_r(\d+)',f)[1]),qps=2048e6/a('elapsed_us')[0],elapsed_ms=a('elapsed_us')[0]/1000,p50_us=float(np.median(a('latency_us'))),p99_us=float(np.percentile(a('latency_us'),99)),recall=a('recall')[0],good=a('good')[0])
    groups.setdefault(key,[]).append(r);allrows.append(r)
out={k:dict(runs=v,median={m:float(np.median([r[m] for r in v])) for m in ['qps','elapsed_ms','p50_us','p99_us','recall']}) for k,v in groups.items()}
paired={}
for key in groups:
    if not key.endswith('_s0'):continue
    other=key[:-1]+'1'
    base=sorted(groups[key],key=lambda x:x['rep']);opt=sorted(groups[other],key=lambda x:x['rep'])
    paired[key[:-3]]={m:[100*(a[m]-b[m])/a[m] for a,b in zip(base,opt)] for m in ['elapsed_ms','p50_us','p99_us']}
result=dict(summary=out,paired_percent_reduction=paired,quality_range=[min(r['recall'] for r in allrows),max(r['recall'] for r in allrows)],min_good=min(r['good'] for r in allrows))
Path('paired_summary.json').write_text(json.dumps(result,indent=2))
for k,v in out.items():print(k,v['median'])
print('paired',json.dumps(paired))
# Counter values retain profiler units, avoiding confusion between cycles, percentages and time.
metrics={}
for name in ['search_b1','search_b32']:
    rows=list(csv.DictReader(open(name+'.csv')));units=rows[0];r=rows[-1]
    keys=[k for k in r if any(t in k for t in ['average_warps_issue_stalled_barrier_per_issue','average_warps_issue_stalled_long_scoreboard_per_issue','average_warps_issue_stalled_short_scoreboard_per_issue','average_warps_issue_stalled_math_pipe_throttle_per_issue','dram__bytes_read.sum','dram__bytes_write.sum','gpu__time_duration.sum']) or ('sass_thread_inst_executed_op_f' in k and k.endswith('sum.per_cycle_elapsed'))]
    metrics[name]={k:dict(value=r[k],unit=units[k]) for k in keys}
Path('counter_summary.json').write_text(json.dumps(metrics,indent=2))
