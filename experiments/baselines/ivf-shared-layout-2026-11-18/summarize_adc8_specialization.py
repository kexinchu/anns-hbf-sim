"""Remote complete-only paired attribution; never replace nine-arm timing inputs."""
import hashlib,json,socket
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
D=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6/adc8_specialization_control_v1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
c=json.loads((D/'complete.json').read_text());assert c['complete'] and c['rows']==384
assert sha(D/'rows.jsonl')==c['rows_sha256']
rows=[json.loads(x) for x in (D/'rows.jsonl').read_text().splitlines()]
qids=sorted({x['qid'] for x in rows});assert len(qids)==64
summary={}
for key in ('wall_ms','setup_lut_ms','adc_ms','selection_ms'):
 values={}
 for mode in ('legacy','specialized'):
  group=[[x for x in rows if x['qid']==q and x['implementation']==mode] for q in qids]
  assert all(len(g)==3 and {x['repeat'] for x in g}=={0,1,2} for g in group)
  values[mode]=np.array([np.median([x[key] for x in g])*1000 for g in group])
 delta=values['specialized']-values['legacy'];se=float(delta.std(ddof=1)/np.sqrt(64))
 summary[key.replace('_ms','_us')]=dict(
  mean_query_median_legacy=float(values['legacy'].mean()),
  mean_query_median_specialized=float(values['specialized'].mean()),
  mean_paired_query_median_difference=float(delta.mean()),
  descriptive_normal95_interval=[float(delta.mean()-1.96*se),float(delta.mean()+1.96*se)],
  all_pass_mean_legacy=float(np.mean([x[key] for x in rows if x['implementation']=='legacy'])*1000),
  all_pass_mean_specialized=float(np.mean([x[key] for x in rows if x['implementation']=='specialized'])*1000))
for qi in qids:
 group=[x for x in rows if x['qid']==qi]
 assert len({x['scores_sha256'] for x in group})==len({x['positions_sha256'] for x in group})==1
out=D/'paired_summary.json';assert not out.exists()
out.write_text(json.dumps(dict(complete=True,source_sha256=sha(Path(__file__)),
 producer_complete_sha256=sha(D/'complete.json'),query_units=64,all_score_and_position_parity=True,
 summary=summary,scope='Compile/JIT and correctness checks excluded; paired64 exposed diagnostic, three within-query passes, controlled256MiB writes not proven DRAM-cold. Attribution only: do not substitute into original nine-arm costs or change their winner.'),indent=2))
print(out.read_text())
