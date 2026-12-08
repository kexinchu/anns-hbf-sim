from pathlib import Path
import json,statistics as st,csv
p=Path('/home/kec23008/hbf-gemm-issue-2026-11-20');rows=json.loads((p/'deployment_results.json').read_text());base={r['repeat']:r for r in rows if r['policy']==-1};out=[]
for policy in [-1,50]:
 rr=[r for r in rows if r['policy']==policy];d=[base[r['repeat']]['wall_ms']-r['wall_ms'] for r in rr];ci=2.093*st.stdev(d)/len(d)**.5
 out.append(dict(policy=policy,n=len(rr),wall_ms=st.mean(r['wall_ms'] for r in rr),sd_ms=st.stdev(r['wall_ms'] for r in rr),stages_ms={k:st.mean(r['stages_ms'][k] for r in rr) for k in rr[0]['stages_ms']},effective_TFLOPs=rr[0]['useful_flops']/st.mean(r['wall_ms'] for r in rr)/1e9,gemm_useful_TFLOPs=rr[0]['useful_flops']/st.mean(r['stages_ms']['gemm'] for r in rr)/1e9,paired_saved_ms=st.mean(d),paired_saving_95pct_t_interval=[st.mean(d)-ci,st.mean(d)+ci],live_bytes=max(r['gpu_live_bytes'] for r in rr),recall=min(r['recall'] for r in rr),set_agreement=min(r['set_agreement'] for r in rr)))
(p/'deployment_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if (p/'fma_count.csv').exists():
 rr=list(csv.DictReader((p/'fma_count.csv').open()));r=rr[-1];vals={k:v for k,v in r.items() if 'op_ffma' in k or 'op_fmul' in k or 'op_fadd' in k};(p/'fma_counts.json').write_text(json.dumps(vals,indent=2));print(json.dumps(vals,indent=2))
