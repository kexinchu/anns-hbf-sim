"""Remote-only post-timing consolidation; requires completed full-R FP64 audits."""
import hashlib,json,pathlib,socket
assert socket.gethostname().split('.')[0]=='cloudsys01'
import numpy as np
r=pathlib.Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
agg=json.loads((r/'capacity1792-test-sequence-001/aggregate.json').read_text());assert agg['complete']
gt=np.load(r/'gt32m_cuvs/strict_gt_ids_8704.npy');excluded={5013,5313,7086,7253};keep=[i for i in range(4096) if i+4608 not in excluded]
rows=[];common=None
for a in agg['rows']:
 d=pathlib.Path(a['summary_path']);s=json.loads(d.read_text());assert sha(d)==a['summary_sha256'] and s['complete'] and s['eligible'] and s['queries']==[4608,8704]
 cal=json.loads(pathlib.Path(s['config']['freeze']).read_text());assert s['identity']==cal['identity'] and s['frozen_configuration']==cal['frozen_configuration']
 for p,h in s['identity'].items():assert sha(p)==h
 gate=json.loads((d.parent/'input_gate.json').read_text());assert gate==json.loads((pathlib.Path(s['config']['freeze']).parent/'input_gate.json').read_text())
 if common is None:common=gate
 else:assert gate==common
 for p,st in s['file_stat_freeze'].items():
  t=pathlib.Path(p).stat();assert [t.st_size,t.st_mtime_ns]==st
 for rec in s['records']:
  m=rec['memory'];assert m['shared_device_peak']<=1984<<20 and m['physical_sample_delta_from_initial_context']<=2<<30 and m['shared_pinned_host_peak']<=16<<30
 assert {(x['rep'],x['query']) for x in s['records']}=={(rep,q) for rep in range(3) for q in range(4608,8704,128)}
 au=json.loads((d.parent/'independent_candidate_audit.json').read_text());assert len(au['reports'])==96
 assert {(int(pathlib.Path(x['path']).name.split('-r')[1].split('-q')[0]),x['query_rows'][0]) for x in au['reports']}=={(rep,q) for rep in range(3) for q in range(4608,8704,128)}
 assert all(x['fp64_answer_set_disagreement_rows']==0 and abs(x['candidate_coverage']-x['answer_recall'])<1e-12 for x in au['reports'])
 ans=np.load(d.parent/'answers.npy');assert ans.shape==(3,4096,10)
 quality=[]
 for rep in range(3):
  for q in range(4608,8704,128):assert np.array_equal(np.load(d.parent/f'candidates-r{rep}-q{q}.npz')['answer'],ans[rep,q-4608:q-4608+128])
  hits=np.array([len(set(map(int,x))&set(map(int,gt[4608+i]))) for i,x in enumerate(ans[rep])]);recall=float(hits.mean()/10)
  assert abs(recall-s['quality'][rep]['recall'])<1e-12 and recall>=.96
  quality.append({'rep':rep,'recall':recall,'deduplicated_recall':float(hits[keep].mean()/10),'effective_N':len(keep)})
 rows.append({'arm':a['arm'],'quality':quality,'service_ms_each_rep':[x['sum_batch_service_ms'] for x in a['reps']],'median_service_ms':a['median_sum_batch_service_ms'],'memory':a['memory'],'fp64_set_disagreements':0,'fp64_order_only':sum(x['fp64_answer_order_only_disagreement_rows'] for x in au['reports']),'summary_sha256':sha(d),'audit_sha256':sha(d.parent/'independent_candidate_audit.json')})
v={x['arm']:x['median_service_ms'] for x in rows}
out={'complete':True,'independent_quality_budget_identity_pass':True,'rows':rows,'excluded_source_ids':sorted(excluded),'joint_median_latency_reduction_vs':{k:1-v['joint_ordinary_greedy']/z for k,z in v.items() if k!='joint_ordinary_greedy'},'limits':['3 repetitions; no significance or robust 2pct gain claim','rep0 startup slower; all reps preserved','sum batch service, not continuous throughput','1536 and1792 runs not concurrent paired capacity experiment','physical allocation guard sampled; context reported separately','full32M base hash inherited from frozen input gates; current file stat checked, not rehashed65GB']}
(r/'capacity1792-independent-final-audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
