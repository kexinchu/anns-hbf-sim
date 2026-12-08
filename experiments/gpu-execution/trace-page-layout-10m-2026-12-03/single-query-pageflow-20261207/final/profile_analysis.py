from pathlib import Path
import json,csv,collections
P=Path(__file__).resolve().parent
a=json.loads((P/'source_pc.json').read_text());out=[];hot=[]
for r in a:
 name=['Ac','B'][r['action']//6]+'_'+['ffma','split4','page_batch_ffma','page_batch_tc','page_flow_ffma','page_flow_tc'][r['action']%6];pcs=r['pcs'];total=r['totals'].get('smsp__pcsamp_sample_count',0)
 assert sum(x['metrics'].get('smsp__pcsamp_sample_count',0) for x in pcs)==total
 row=dict(path=name,samples=total,instructions=r['totals'].get('inst_executed'),hmma=sum(x['metrics'].get('inst_executed',0) for x in pcs if 'HMMA.' in x['sass']),hfma2=sum(x['metrics'].get('inst_executed',0) for x in pcs if 'HFMA2' in x['sass']),ffma=sum(x['metrics'].get('inst_executed',0) for x in pcs if 'FFMA' in x['sass']))
 grouped=collections.defaultdict(collections.Counter)
 for x in pcs:
  key=f'{Path(x["file"]).name}:{x["line"]}'
  for k,v in x['metrics'].items():grouped[key][k]+=v
 row['source_groups']={k:dict(v) for k,v in sorted(grouped.items(),key=lambda kv:kv[1].get('smsp__pcsamp_sample_count',0),reverse=True)}
 out.append(row)
 for x in sorted(pcs,key=lambda x:x['metrics'].get('smsp__pcsamp_sample_count',0),reverse=True)[:30]:
  hot.append(dict(path=name,pc=x['pc'],source=f'{Path(x["file"]).name}:{x["line"]}',sass=x['sass'].strip(),samples=x['metrics'].get('smsp__pcsamp_sample_count',0),long_scoreboard=x['metrics'].get('smsp__pcsamp_warps_issue_stalled_long_scoreboard',0),barrier=x['metrics'].get('smsp__pcsamp_warps_issue_stalled_barrier',0)))
(P/'profile_analysis.json').write_text(json.dumps(out,indent=2))
with (P/'hotspots.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(hot[0]));w.writeheader();w.writerows(hot)
for r in out:print({k:v for k,v in r.items() if k!='source_groups'})
