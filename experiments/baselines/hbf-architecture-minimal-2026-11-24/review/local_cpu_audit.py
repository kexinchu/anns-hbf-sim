from pathlib import Path
import hashlib,json,csv,collections
import numpy as np
P=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
report={'scope':'CPU-only local archival checks; not GPU rerun, not complete independent recall check without fullGT','inputs':{}}
D=P/'a/rabitq-evidence/unified';ids=np.fromfile(D/'test_b8/m2_p2048_B128.i64',np.int64).reshape(4096,10)
assert ids.min()>=0 and ids.max()<10004480 and all(len(set(x))==10 for x in ids)
assert sha(D/'test_b8/m2_p2048_B128.i64')==json.loads((D/'answer-audit.json').read_text())['answers_sha256']
rq=np.load(D/'test-recall-perquery.npy');summ=json.loads((D/'test-summary.json').read_text());assert abs(rq.mean()-summ['recall_at10'])<1e-12
rows=list(csv.DictReader((D/'test_b8/m2_p2048_B128.csv').open()))
for rep in (1,2):
 rr=[r for r in rows if int(r['repeat'])==rep];assert [int(r['lo']) for r in rr]==list(range(0,4096,128));ms=sum(float(r['wall_us']) for r in rr)/1e6;s=next(x for x in summ['results'] if x['repeat']==rep);assert abs(ms-s['wall_seconds'])<1e-9 and abs(4096/ms-s['wall_qps'])<1e-7
report['rabitq']={'last_repeat_ids_valid_unique':True,'recall_vector_mean_matches':float(rq.mean()),'timed_passes_recomputed':2,'per_repeat_ids_archived':False,'driver_sha_matches':sha(P/'a/rabitq-evidence/rabitq_laion.cu')==json.loads((D/'frozen.json').read_text())['driver_sha256']}
D=P/'c/evidence/direct4096-sgemm-formal-v1';aa=np.load(D/'answers.npy').reshape(3,4096,10);assert np.array_equal(aa[0],aa[1]) and np.array_equal(aa[0],aa[2]);assert aa.min()>=0 and aa.max()<10004480 and all(len(set(x))==10 for x in aa[0]);ss=json.loads((D/'summary.json').read_text());assert ss['complete']
rows=[json.loads(s) for s in (D/'timeline.jsonl').read_text().splitlines()];
for rep in range(3):
 rr=[r for r in rows if r['rep']==rep];assert [r['lo'] for r in rr]==list(range(512,4608,128));assert all(r['hi']-r['lo']==128 and r['begin_ns']<=r['route_begin_ns']<=r['route_end_ns']<=r['end_ns'] for r in rr);assert all(a['end_ns']<=b['begin_ns'] for a,b in zip(rr,rr[1:]));sv=sum(r['wall_s'] for r in rr);analysis=json.loads((D/'analysis.json').read_text());assert abs(4096/sv-analysis['service_qps'][rep])<1e-9;assert sum(r['transferred_bytes'] for r in rr)/4096==analysis['bytes_per_query']
report['c_timeline_schema']=list(rows[0]);report['c']={'three_pass_ids_identical_valid_unique':True,'query_outputs':3*4096,'analysis_payload_sha_matches':hashlib.sha256(aa.tobytes()).hexdigest()==json.loads((D/'analysis.json').read_text())['answers_sha256'],'rows':len(rows)}
for d in ['direct128-native-v2','direct128-sgemm-v3']:
 cc=json.loads((P/'c/evidence'/d/'config.json').read_text());report.setdefault('c_performance_pilots',[]).append({'name':d,'start':cc['start'],'count':cc['count'],'overlap_final_evaluation':True})
D=P/'c/evidence';a=np.load(D/'paired128-candidate-v1/answers.npy');b=np.load(D/'paired128-block-v2/answers.npy');assert np.array_equal(a,b);assert a.shape==(384,10);assert all(np.array_equal(a[:128],a[i*128:(i+1)*128]) for i in range(3));report['c_paired']={'outputs':384,'P1_P2_three_pass_ids_equal':True}
B=json.loads((P/'b/results/formal_summary.json').read_text());report['b_formal_summary']=[]
for r in B:
 if r['name'].startswith('formal_'):
  assert abs(float(np.median(r['wall_ms']))-r['median_ms'])<1e-8 and abs(4096/(r['median_ms']/1000)-r['qps'])<1e-7 and r['algo_bytes']<=8*1024**3 and r['pinned_bytes']<=1024**3 and all(x==0 for x in r['major_faults']+r['inblocks']);report['b_formal_summary'].append({'name':r['name'],'qps_recomputed':r['qps'],'budget_and_fault_summary_consistent':True,'full_ids_paths_not_local':True})
for f in [P/'PROTOCOL.md',P/'BASELINES.md',P/'a/RABITQ_RESULT.md',P/'b/RESULTS.md',P/'c/RESULTS.md',P/'shared/cagra_endpoint.py',P/'shared/rate_limited_store.py']:report['inputs'][str(f.relative_to(P))]=sha(f)
(P/'review/local_cpu_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
