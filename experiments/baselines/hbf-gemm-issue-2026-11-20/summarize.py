import json,statistics as st
from pathlib import Path
p=Path('/home/kec23008/hbf-gemm-issue-2026-11-20');d=json.loads((p/'final_results.json').read_text());rows=d['rows'];base={r['repeat']:r for r in rows if r['name']=='original_100'};out=[]
for name in dict.fromkeys(r['name'] for r in rows):
 rr=[r for r in rows if r['name']==name];tt=[r['wall_ms'] for r in rr];delta=[base[r['repeat']]['wall_ms']-r['wall_ms'] for r in rr];ci=2.201*st.stdev(delta)/len(delta)**.5
 out.append(dict(name=name,n=len(rr),endpoint_ms=st.mean(tt),endpoint_sd_ms=st.stdev(tt),paired_saved_ms=st.mean(delta),paired_saving_95pct_t_interval=[st.mean(delta)-ci,st.mean(delta)+ci],stage_ms={k:st.mean(r['stages_ms'][k] for r in rr) for k in rr[0]['stages_ms']},effective_TFLOPs=rr[0]['useful_flops']/st.mean(tt)/1e9,gemm_useful_TFLOPs=rr[0]['useful_flops']/st.mean(r['stages_ms']['gemm'] for r in rr)/1e9,issued_flops=rr[0]['tile_fma_flops'],live_bytes=max(r['gpu_live_bytes'] for r in rr),recall=min(r['recall'] for r in rr),set_agreement=min(r['set_agreement'] for r in rr)))
(p/'summary.json').write_text(json.dumps(dict(rows=out,repack=d['repack']),indent=2));print(json.dumps(out,indent=2))
