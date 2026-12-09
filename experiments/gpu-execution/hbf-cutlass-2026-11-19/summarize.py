import json,statistics as s
from pathlib import Path
r=json.load(open('results.json'))
summary=[]
for refresh in [False,True]:
 for job in sorted({x['job'] for x in r['rows']}):
  rr=[x for x in r['rows'] if x['job']==job and x['refresh']==refresh];t=s.mean(x['wall_ms'] for x in rr);f=s.mean(x['useful_flops'] for x in rr)
  summary.append(dict(job=job,refresh=refresh,wall_ms=t,effective_TFLOPs=f/t/1e9,stages_ms={k:s.mean(x['stages_ms'][k] for x in rr) for k in rr[0]['stages_ms']},recall=s.mean(x['recall'] for x in rr),agreement=min(x['set_agreement'] for x in rr),score_bytes=rr[0].get('score_bytes'),logical_gemm_flops=rr[0].get('logical_gemm_flops'),tile_fma_flops=rr[0].get('tile_fma_flops'),useful_flops=f))
Path('summary.json').write_text(json.dumps(dict(best=r['best'],summary=summary),indent=2));print(json.dumps(summary,indent=2))
