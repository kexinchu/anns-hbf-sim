from pathlib import Path
import json,statistics as st
p=Path('/home/kec23008/hbf-gemm-async-2026-11-20');rows=json.loads((p/'final_results.json').read_text())['rows'];base={r['repeat']:r for r in rows if r['job']=='baseline'};out=[]
for job in dict.fromkeys(r['job'] for r in rows):
 rr=[r for r in rows if r['job']==job];d=[base[r['repeat']]['wall_ms']-r['wall_ms'] for r in rr];ci=2.201*st.stdev(d)/len(d)**.5
 out.append(dict(job=job,family=rr[0]['family'],variant=rr[0]['variant'],n=len(rr),wall_ms=st.mean(r['wall_ms'] for r in rr),stages_ms={k:st.mean(r['stages_ms'][k] for r in rr) for k in rr[0]['stages_ms']},effective_TFLOPs=rr[0]['useful_flops']/st.mean(r['wall_ms'] for r in rr)/1e9,paired_saved_ms=st.mean(d),paired_saving_95pct_t_interval=[st.mean(d)-ci,st.mean(d)+ci],gpu_live_bytes=max(r['gpu_live_bytes'] for r in rr),recall=min(r['recall'] for r in rr),set_agreement=min(r['set_agreement'] for r in rr)))
(p/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
