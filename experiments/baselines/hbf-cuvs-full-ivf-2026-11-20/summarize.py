import json,statistics as st
from pathlib import Path
P=Path('/home/kec23008/hbf-cuvs-full-ivf-2026-11-20');data=json.loads((P/'results.json').read_text());rows=data['rows'];summary=[]
for name in ['composed','cuvs_full']:
 rr=[r for r in rows if r['name']==name];times=[r['wall_ms'] for r in rr]
 summary.append(dict(name=name,n=len(rr),wall_ms=st.mean(times),std_ms=st.stdev(times),min_ms=min(times),max_ms=max(times),queries_per_second=2048000/st.mean(times),effective_TFLOPs=475681488800/st.mean(times)/1e9,recall=min(r['recall'] for r in rr),agreement=min(r['set_agreement'] for r in rr),stages_ms={k:st.mean(r['stages_ms'][k] for r in rr) for k in rr[0]['stages_ms']},cupy_live=max(r['cupy_live'] for r in rr),cupy_reserved=max(r['cupy_reserved'] for r in rr),rmm_live=max(r['rmm_live'] for r in rr),rmm_peak=max(r['rmm_peak'] for r in rr),rmm_reserved=max(r['rmm_reserved'] for r in rr)))
out=dict(summary=summary,latency_ratio=summary[1]['wall_ms']/summary[0]['wall_ms'],index_audit=data['index_audit']);(P/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
