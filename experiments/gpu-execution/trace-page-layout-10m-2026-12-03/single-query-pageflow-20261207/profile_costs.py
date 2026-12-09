from pathlib import Path
import json,csv
p=Path(__file__).resolve().parent;data=json.loads((p/'source_pc.json').read_text());out=[]
for r in data:
 row={'mode':['Ac','B'][r['action']//6],'kernel':['ffma','split4','page_batch_ffma','page_batch_tc','page_flow_ffma','page_flow_tc'][r['action']%6]}
 for op in ['HMMA','FFMA','BAR.SYNC','ATOM','RED','LDG','STG','LDS','STS']:
  row[op]=sum(x['metrics'].get('inst_executed',0) for x in r['pcs'] if op in x['sass'])
 row['samples']=r['totals'].get('smsp__pcsamp_sample_count',0)
 for kind in ['barrier','long_scoreboard','short_scoreboard','wait']:
  row[kind+'_samples']=sum(x['metrics'].get('smsp__pcsamp_warps_issue_stalled_'+kind,0) for x in r['pcs'])
 out.append(row)
with (p/'source_metrics.csv').open() as f:
 rd=csv.DictReader(f);u=next(rd);metrics=list(rd)
keys=['dram__bytes_read.sum','dram__bytes_write.sum','dram__bytes.sum.per_second','l1tex__t_sector_hit_rate.pct','lts__t_sector_hit_rate.pct','smsp__pcsamp_dropped_bytes','sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed']
assert len(metrics)==len(out)
for a,m in zip(out,metrics):
 for k in keys:a[k]=float(m[k].replace(',',''))
 assert a['smsp__pcsamp_dropped_bytes']==0
(p/'profile_costs.json').write_text(json.dumps(dict(units={k:u[k] for k in keys},rows=out),indent=2))
with (p/'profile_costs.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
print(json.dumps(out,indent=2))
