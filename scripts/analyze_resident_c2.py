"""Post-verdict attribution only. Does not fit or change predictions."""
import json,pathlib,sys,statistics
r=pathlib.Path(sys.argv[1]);c=pathlib.Path(sys.argv[2]);records=json.loads((c/'records.json').read_text());summary=[]
for beam in [16,32,64,128,256]:
 rows=[]
 for v in records:
  if v['beam']!=beam or v['split']!='validation':continue
  d=json.loads((r/f"B2-{beam}-{v['query']}.json").read_text());st=d['stage_ns'];memory=st[0][3];compute=st[0][4]
  for i,s in enumerate(d['steps']):
   t=st[i+1];memory+=t[1]+(t[3] if s['new'] else 0);compute+=t[0]+t[2]+t[4]
  actual=d['diagnostic_gpu_ns']
  rows.append(dict(predicted_memory_ns=v['payload_memory_ps']/1000,observed_payload_stage_ns=memory,predicted_nonpayload_ns=v['nonpayload_ps']/1000,observed_nonpayload_including_unassigned_ns=actual-memory,observed_compute_stage_ns=compute,observed_unassigned_ns=actual-memory-compute,observed_diagnostic_ns=actual,observed_plain_ns=d['plain_gpu_ns'],signed_total_error_ns=v['predicted_ps']/1000-actual))
 summary.append(dict(beam=beam,queries=len(rows),means={k:statistics.mean(v[k] for v in rows) for k in rows[0]}))
result=dict(scope='post-verdict diagnostic attribution; observed heldout stages are not prediction inputs',groups=summary)
(c/'attribution.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
