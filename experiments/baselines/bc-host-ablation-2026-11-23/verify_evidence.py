#!/usr/bin/env python3
"""Reconcile all executed cases and detailed native host timelines."""
import collections,hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parent;e=p/'evidence';out=p/'FINAL_AUDIT.json';assert not out.exists()
phases=['page-tune','pipe-tune-v2','pipe-refine','pipe-concurrency','fill-tune','confirmation','fill-confirmation','aisaq-repair','profiles','fill-profiles']
ledger={};failed=[];candidate_count=0
for phase in phases:
 rows=json.loads((e/phase/'rows.json').read_text());complete=json.loads((e/phase/'complete.json').read_text())
 assert complete['cases']==len(rows)
 for r in rows:
  if r['returncode']:
   failed.append(dict(phase=phase,name=r['name'],rc=r['returncode']));continue
  assert r['run']['measured_budget_pass']
  if phase in ['confirmation','fill-confirmation','aisaq-repair'] and not r['name'].split('-')[1]=='anchor':
   assert r['summary']['recall_at_10']>=.99;candidate_count+=1
 ledger[phase]=dict(attempted=len(rows),passed=sum(r['returncode']==0 for r in rows),failed=sum(r['returncode']!=0 for r in rows))
 assert ledger[phase]['failed']==complete['failed']
assert len(failed)==5 and all(x['phase']=='confirmation' for x in failed)
audit=json.loads((p/'final-fp64-audit.json').read_text());assert audit['complete']
all_summaries={str(x.parent.relative_to(e)) for x in e.rglob('summary.json')}
assert all_summaries=={x['case'] for x in audit['cases']}
assert all(x['maxerr']==0 for x in audit['cases'])
trace_queries=0;trace_reads=0;trace_misses=0;traces=0
for phase,analysis in [('profiles','timeline-main'),('fill-profiles','timeline-fill')]:
 for cp in (e/phase).glob('*/configuration.json'):
  cfg=json.loads(cp.read_text());rp=cp.parent/f"native.L{cfg['L']}.jsonl";rows=[json.loads(x) for x in rp.read_text().splitlines()]
  an=json.loads((e/analysis/(cp.parent.name+'.json')).read_text());assert an['all_invariants_pass']
  assert an['source_sha256']==hashlib.sha256(rp.read_bytes()).hexdigest()
  for r in rows:
   born={v[2]:(v[0],v[3]) for v in r['host_events'] if v[1]==1}
   ends={v[2]:v[0] for v in r['host_events'] if v[1]==6}
   for node,offset,length,selected,sb,se,cq,pub,hit in r['host_reads']:
    parent=born[node][1]
    if parent!=4294967295:assert parent in ends and ends[parent]<=selected
   assert r['requested_bytes']==r['completed_bytes']==r['request_count']*4096
   trace_reads+=r['request_count'];trace_misses+=r['host_misses'];trace_queries+=1
  traces+=1
result=dict(complete=True,phases=ledger,confirmation_candidates=candidate_count,failed_launches=failed,fp64_cases=len(audit['cases']),fp64_distances=audit['total_distances'],profile_cases=traces,profile_queries=trace_queries,profile_logical_reads=trace_reads,profile_misses=trace_misses,all_trace_sources_match=True,first_parent_scoring_finished_before_child_read_selection=True,scope='FP64 output audit executed independently on cloudsys02; local cross-check of every phase, final quality/budget and timeline byte/parent invariants. Not an independent-agent review or proof of hardware state.')
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
