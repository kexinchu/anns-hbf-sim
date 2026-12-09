"""CPU-only evidence audit, run on cloudsys02 after all INT8 GPU work ends."""
import json,hashlib,socket
from pathlib import Path
import numpy as np
assert socket.gethostname().split('.')[0]=='cloudsys02'
p=Path(__file__).resolve().parent
reference=np.load(p/'bigann-data/reference_keys.npy')[128:]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def stat(v):
 a=np.asarray(v);return dict(count=int(a.size),mean_ms=float(a.mean()),p50_ms=float(np.quantile(a,.5)),p99_ms=float(np.quantile(a,.99)),min_ms=float(a.min()),max_ms=float(a.max()))
datasets={}
for name in ('int8-main-v1','int8-tracegraph-v1','int8-tracegraph-v2'):
 d=json.loads((p/name/'results.json').read_text());assert d['complete'] and d['status']=='pass' and d['successful_shapes']==8
 for k,v in d['sources'].items():assert sha(p/k)==v,(name,k)
 for answer in d['answers']:
  path=p/name/answer['file'];assert sha(path)==answer['sha256'];a=np.load(path)
  assert a.shape==(896,10) and np.array_equal(a,reference),(name,str(path))
 if name.endswith('v2'):
  assert len(d['answers'])==24
  assert sha(p/'bigann_int8_tracegraph_v2.py')==d['independent_tracegraph_wrapper_sha256']
  for a in d['answers']:
   assert a['query_count']==896 and a['query_start']==128 and a['batch_offsets']==list(range(128,1024,a['batch']))
 datasets[name]=d
summary=[]
for B in (1,8,32,128):
 for N in (1,4):
  r=dict(batch=B,columns=N)
  for name,field,label in [('int8-main-v1','batch_wall_ms','ordinary_host'),('int8-tracegraph-v1','batch_gpu_span_ms','resident_no_extra_touch'),('int8-tracegraph-v2','batch_gpu_span_ms','resident_touch32MiB')]:
   rr=[v for v in datasets[name]['rows'] if v.get('batch')==B and v.get('columns')==N and field in v]
   assert len(rr)==3 and sorted(v['repeat'] for v in rr)==[0,1,2]
   for v in rr:
    assert len(v[field])*B==896 and v['exact_top10_agreement']
    if name.endswith('v2'):assert v['batch_offsets']==list(range(128,1024,B))
   r[label]=dict(aggregate=stat(np.concatenate([v[field] for v in rr])),repeats=[stat(v[field]) for v in rr])
  summary.append(r)
activities=[]
for name in ('int8-activity-b128-n1-v2','int8-activity-b128-n4'):
 d=json.loads((p/(name+'.summary.json')).read_text());s=d['summary'];assert s['complete'] and s['kernel_records']==5 and s['dropped_records']==s['errors']==s['invalid_timestamps']==0
 activities.append(dict(name=name,summary=s,kernels=d['kernels'],names=d['by_name'],raw_sha256=sha(p/(name+'.jsonl'))))
result=dict(status='pass',configurations=summary,all_saved_answers_match_old_reference=True,v2_saved_answer_arrays=24,v2_verified_queries=8*3*896,
 source_sha256=sha(p/'bigann_int8.py'),extension_sha256=sha(p/'bigann_int8_kernels.cu'),tracegraph_v2_sha256=sha(p/'bigann_int8_tracegraph_v2.py'),activities=activities,
 scope='Matched resident primary comparison is v2: every graph preceded by same-stream 32MiB add outside timed nodes. v1 remains no-extra-touch control. Host main and activity runs separate; no old ordinary baseline rerun. API INT8 implementation supported and exact; actual Tensor Core instruction use unproven.',
 retained_failure='int8-profile-b128-n1 failed before Activity.start due wrapper namespace NameError. Fixed independent wrapper used new n1-v2; ordinary/graph sources untouched.')
(p/'INT8_FINAL_AUDIT.json').write_text(json.dumps(result,indent=2))
for r in summary:print(r['batch'],r['columns'],r['ordinary_host']['aggregate']['mean_ms'],r['resident_no_extra_touch']['aggregate']['mean_ms'],r['resident_touch32MiB']['aggregate']['mean_ms'])
print('AUDIT_PASS',result['v2_verified_queries'])
