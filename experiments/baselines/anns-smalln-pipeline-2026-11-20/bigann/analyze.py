"""Remote CPU-only audit and summaries; no CuPy import or GPU context."""
from pathlib import Path
import json,hashlib,socket,re
import numpy as np
assert socket.gethostname().split('.')[0]=='cloudsys02'
p=Path(__file__).resolve().parent;out=p/'main-v2';d=json.loads((out/'results.json').read_text());assert d['complete']
ref=np.load('/dev/shm/kec23008-anns-distance-shapes-20261119/bigann-data/reference_keys.npy')[128:1024]
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for n,h in d['sources'].items():assert sha(p/n)==h,(n,'sourcechanged')
for a in d['answers']:
 f=out/a['file'];assert sha(f)==a['sha256'];x=np.load(f);assert x.shape==(896,10) and np.array_equal(x,ref),a['file']
assert len(d['answers'])==156
summary=[]
for B in (1,8,32,128):
 for label in ('dp','matrix_unfused','matrix_fused','same_mainloop_unfused'):
  rr=[r for r in d['rows'] if r['batch']==B and r['label']==label]
  resident=[r for r in rr if r['scope']=='resident_confirmation'];assert len(resident)==3
  for r in resident:assert len(r['batch_graph_span_ms'])*B==896
  g=np.concatenate([r['batch_graph_span_ms'] for r in resident]);row=dict(batch=B,label=label,variant=d['choices'][str(B)][label],resident_mean_ms=float(g.mean()),resident_p99_ms=float(np.quantile(g,.99)))
  for mode in ('serial','async'):
   rows=[r for r in rr if r['scope']=='host_payload_finite_stream' and r['mode']==mode];assert len(rows)==3
   for r in rows:
    logs=r['batch_log'];assert len(logs)*B==896
    assert [v['query_start'] for v in logs]==list(range(128,1024,B))
    assert [v['slot'] for v in logs]==[j%3 for j in range(len(logs))]
    assert not r['pinned_ready'] and not r['ordinary_timing_instrumentation']
   times=[r['wall_ms'] for r in rows];row[mode+'_ms']=times;row[mode+'_mean_ms']=float(np.mean(times));row[mode+'_qps']=896000/float(np.mean(times))
  row['async_speedup']=row['serial_mean_ms']/row['async_mean_ms'];summary.append(row)
ready=[]
for label in ('dp','matrix'):
 for mode in ('serial','async'):
  rr=[r for r in d['rows'] if r['scope']=='pinned_ready_finite_stream' and r['label']==label and r['mode']==mode]
  assert len(rr)==3 and all(r['pinned_ready'] and len(r['batch_log'])==7 for r in rr)
  ready.append(dict(label=label,mode=mode,wall_ms=[r['wall_ms'] for r in rr],mean_ms=float(np.mean([r['wall_ms'] for r in rr]))))
profiles=[]
for folder in sorted(p.glob('profile-*/results.json')):
 r=json.loads(folder.read_text());assert r['complete'] and r['query_count']==896 and r['batch_count']==7
 assert np.array_equal(np.load(folder.parent/'answers.npy'),ref)
 assert sha(folder.parent/'answers.npy')==r['answers_sha256']
 records=[json.loads(x) for x in (folder.parent/'activity.jsonl').read_text().splitlines()]
 status=[x for x in records if x['type']=='summary'];assert len(status)==1 and status[0]['complete'] and not status[0]['dropped_records'] and not status[0]['errors'] and not status[0]['invalid_timestamps']
 profiles.append(dict(directory=folder.parent.name,summary=status[0],answer_match=True,source_sha256=sha(folder)))
assert len(profiles)==10
sass=(p/'smalln.sass.txt').read_text();static=[]
for section in sass.split('Function :')[1:]:
 fn=section.splitlines()[0].strip();static.append(dict(symbol=fn,static_HMMA_occurrences=section.count('HMMA.'),static_FFMA_occurrences=section.count('FFMA ')))
audit=dict(complete=True,status='pass',main_source_hashes=d['sources'],saved_answer_arrays=156,saved_confirmation_query_executions=156*896,profiles=profiles,summary=summary,pinned_ready=ready,pinned_preparation=d['pinned_ready_preparation'],ledger=d['ledger'],static_instruction_manifest=static,
 scope='All numeric analysis on remote CPU. Primary throughput uses whole896-query ordinary makespan including staging and drain; no artificial touch. Resident is separate graph-internal span with32MiB same-stream touch. CUPTI timing diagnostic, not pooled. Static HMMA counts are instruction occurrences in binary, not runtime counters or utilization.')
(p/'SUMMARY.json').write_text(json.dumps(audit,indent=2));print(json.dumps(dict(status='pass',arrays=156,profile_count=len(profiles),summary=summary,pinned_ready=ready),indent=2))
