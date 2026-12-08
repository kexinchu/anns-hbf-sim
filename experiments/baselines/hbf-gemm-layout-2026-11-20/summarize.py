from pathlib import Path
import json,csv,statistics as st,math
p=Path('/home/kec23008/hbf-gemm-layout-2026-11-20')
rows=json.loads((p/'final_results.json').read_text())['rows']
base={r['repeat']:r for r in rows if r['job']=='baseline'}
out=[]
for job in dict.fromkeys(r['job'] for r in rows):
 rr=[r for r in rows if r['job']==job];d=[base[r['repeat']]['wall_ms']-r['wall_ms'] for r in rr]
 se=st.stdev(d)/math.sqrt(len(d))
 a=dict(job=job,wall_ms=st.mean(r['wall_ms'] for r in rr),stages_ms={k:st.mean(r['stages_ms'][k] for r in rr) for k in rr[0]['stages_ms']},saving_ms=st.mean(d),saving_95ci_ms=[st.mean(d)-2.201*se,st.mean(d)+2.201*se])
 a['quality_and_memory']={k:sorted(set(str(r[k]) for r in rr)) for k in rr[0] if 'recall' in k or 'agree' in k or 'bytes' in k}
 out.append(a)
(p/'summary.json').write_text(json.dumps(out,indent=2))
metrics={}
for f in p.glob('*_raw.csv'):
 r=list(csv.DictReader(f.open()))[-1]
 d={k:v for k,v in r.items() if any(t in k for t in ['inst_executed.sum','issue_active.avg.pct','pipe_fma_cycles','warps_active.avg.pct','registers_per_thread','occupancy_limit','warps_issue_stalled','bank_conflicts','wavefronts','time_duration.sum'])}
 if r.get('smsp__inst_executed.sum'):d['non_ffma_warp_inst']=float(r['smsp__inst_executed.sum'])-9646848000
 metrics[f.stem]=d
(p/'metrics_summary.json').write_text(json.dumps(metrics,indent=2))
print(json.dumps(out,indent=2));print(json.dumps(metrics,indent=2))
