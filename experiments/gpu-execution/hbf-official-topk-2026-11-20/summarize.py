import json,statistics as st
from pathlib import Path
P=Path('/home/kec23008/hbf-official-topk-2026-11-20')
out={}
for filename,ref in [('results.json','cached_custom'),('api_results.json','cached_custom')]:
 if not (P/filename).exists():continue
 data=json.loads((P/filename).read_text());rows=data['rows'];base={r['repeat']:r for r in rows if r['name']==ref};ss=[]
 for name in dict.fromkeys(r['name'] for r in rows):
  rr=[r for r in rows if r['name']==name];ts=[r['wall_ms'] for r in rr];ds=[base[r['repeat']]['wall_ms']-r['wall_ms'] for r in rr];mean=st.mean(ts);stages={k:st.mean(r['stages_ms'][k] for r in rr) for k in rr[0]['stages_ms']}
  ss.append(dict(name=name,n=len(rr),wall_ms=mean,std_ms=st.stdev(ts),paired_saving_vs_cached_ms=st.mean(ds),paired_approx95pct_interval_ms=[st.mean(ds)-2.262*st.stdev(ds)/len(ds)**.5,st.mean(ds)+2.262*st.stdev(ds)/len(ds)**.5],stages_ms=stages,selection_and_merge_ms=stages['local_top10']+stages['global_merge'],effective_TFLOPs=rr[0]['useful_flops']/mean/1e9,chunk=rr[0]['chunk'],mode=rr[0]['direct_mode'],recall=rr[0]['recall'],agreement=min(r['set_agreement'] for r in rr),gpu_live_bytes=max(r['gpu_live_bytes'] for r in rr),local_top10_bytes=rr[0]['local_top10_bytes'],scratch_peak=max(r.get('api_scratch_peak',0) for r in rr),pool_reserved_bytes=max(r.get('pool_reserved_bytes',0) for r in rr)))
 out[filename]=dict(summary=ss,config={k:v for k,v in data.items() if k!='rows'})
(P/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
