from pathlib import Path
import json,statistics as st,math,csv
p=Path('/home/kec23008/hbf-gemm-iterator-2026-11-20')
rows=json.loads((p/'results.json').read_text());base={r['repeat']:r for r in rows if r['job']=='baseline'};summary=[]
for job in dict.fromkeys(r['job'] for r in rows):
 rr=[r for r in rows if r['job']==job];diff=[base[r['repeat']]['wall_ms']-r['wall_ms'] for r in rr];se=st.stdev(diff)/math.sqrt(len(diff))
 summary.append(dict(job=job,wall_ms=st.mean(r['wall_ms'] for r in rr),gemm_ms=st.mean(r['stages_ms']['gemm'] for r in rr),saving_ms=st.mean(diff),saving95ci=[st.mean(diff)-2.201*se,st.mean(diff)+2.201*se],recall=sorted(set(r['recall'] for r in rr)),agreement=sorted(set(r['set_agreement'] for r in rr)),gpu_live_bytes=sorted(set(r['gpu_live_bytes'] for r in rr))))
(p/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
