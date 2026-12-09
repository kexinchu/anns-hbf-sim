import json,statistics as st
from pathlib import Path
root=Path('/home/kec23008/hbf-shape-topk-2026-11-20')
rows=json.loads((root/'refined_results.json').read_text())['rows'];names=list(dict.fromkeys(r['name'] for r in rows));out=[]
base={r['repeat']:r for r in rows if r['name']=='baseline'}
for name in names:
 rr=[r for r in rows if r['name']==name];times=[r['wall_ms'] for r in rr];d=[base[r['repeat']]['wall_ms']-r['wall_ms'] for r in rr];mean=st.mean(times)
 out.append(dict(name=name,n=len(rr),wall_ms=mean,median_ms=st.median(times),min_ms=min(times),max_ms=max(times),std_ms=st.stdev(times),paired_saving_ms=st.mean(d),paired_saving_sd_ms=st.stdev(d),paired_saving_95pct_t_interval_ms=[st.mean(d)-2.201*st.stdev(d)/len(d)**.5,st.mean(d)+2.201*st.stdev(d)/len(d)**.5],stages_ms={k:st.mean(r['stages_ms'][k] for r in rr) for k in rr[0]['stages_ms']},effective_TFLOPs=rr[0]['useful_flops']/mean/1e9,tile_fma_flops=rr[0]['tile_fma_flops'],gpu_live_bytes=max(r['gpu_live_bytes'] for r in rr),recall=rr[0]['recall'],set_agreement=min(r['set_agreement'] for r in rr)))
(root/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
