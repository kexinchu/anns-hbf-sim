import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;rows=[]
for p in sorted((D/'free_score_diagnostic').glob('*_2026*.json')):
 r=json.loads(p.read_text());m=r['metrics'];g=r['result']['global'];n=len(r['result']['requests']);qs=[q for q in r['result']['requests'] if q['phase']=='measure']
 assert r['result']['gpu_kind_busy_us'].get('score',0)==0 and r['result']['gpu_kind_busy_us'].get('prep',0)==0
 rows.append(dict(layout=r['layout'],rate=r['stream_metadata']['nominal_rate_qps'] if 'nominal_rate_qps' in r['stream_metadata'] else int(p.stem.split('_')[1]),seed=int(p.stem.split('_')[-1]),**m,senses_per_request=g['senses']/n,globally_unused_per_request=g['globally_unused_prefetch']/n,bank_util=g['measurement_busy_sense_us']/m['measurement_duration_us']/256,link_util=g['measurement_busy_link_us']/m['measurement_duration_us']/16,foreign_spec_bank_block_us=np.mean([q.get('foreign_spec_inservice_bank_block_us',0) for q in qs]),unused_foreign_spec_bank_block_us=np.mean([q.get('globally_unused_foreign_spec_bank_block_us',0) for q in qs])))
(D/'load_report/free_score_diagnostic.json').write_text(json.dumps(rows,indent=2))
lines=['# Free-score conditional diagnostic','','Prep and score execution time are zero; code footprint, HBF resources, causal predictions and readiness feedback remain. These are not deployable timings. Same frozen specs and paired arrivals as main tests.','','|Layout|Nominal QPS|Completed QPS|Mean us|p95 us|p99 us|Sense/query|Unused/query|Bank busy %|Foreign spec bank block us/query|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for layout in ['gorder','porder']:
 for rate in [16000,24000]:
  rs=[r for r in rows if r['layout']==layout and r['rate']==rate];v=lambda k:float(np.mean([r[k] for r in rs]))
  lines.append('|'+ '|'.join([layout,str(rate)]+[f'{v(k):.2f}' for k in ['completed_qps','mean_response_us','p95_response_us','p99_response_us','senses_per_request','globally_unused_per_request']]+[f"{100*v('bank_util'):.2f}",f"{v('foreign_spec_bank_block_us'):.3f}"])+'|')
(D/'load_report/FREE_SCORE.md').write_text('\n'.join(lines))
print('\n'.join(lines))
