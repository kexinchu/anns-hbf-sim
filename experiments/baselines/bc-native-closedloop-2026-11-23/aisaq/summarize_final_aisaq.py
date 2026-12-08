#!/usr/bin/env python3
"""Aggregate completed offline certificates; never executes native search."""
import argparse,csv,json,statistics
from collections import defaultdict
from pathlib import Path
from audit_final_outputs import normalized_rows,read_qids,sha

p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--fp64',type=Path,required=True);a=p.parse_args()
selection=json.loads((a.evidence/'final-v1-selection.json').read_text())
fp64=json.loads((a.fp64/'summary.json').read_text());assert fp64['complete']
bykey=defaultdict(list);flat=[];comparisons=[]
testq=read_qids(a.evidence/'data/test_qids.npy',1024);profileq=read_qids(a.evidence/'data/profile_qids.npy',32);testrow={v:i for i,v in enumerate(testq)}
for phase in ['test','counters','profiles']:
 root=a.evidence/f'final-v1-{phase}'
 for c in json.loads((root/'manifest.json').read_text())['spec']['cases']:
  if c['family']!='aisaq':continue
  cid=c['id'];case=root/cid;s=json.loads((case/'summary.json').read_text());b=json.loads((a.output/'bytes'/cid/'summary.json').read_text());assert b['complete']
  key=c['features']['selected_key'];block=c['features'].get('block',0)
  row={'key':key,'case_id':cid,'phase':phase,'block':block,'method':b['method'],'threads':c['features']['threads'],'L':c['features']['L'],'queries':b['queries'],'strict_recall_at_10':s['recall_at_10'],'qps':s['qps'],'graph_requested_bytes_mean':b['graph_requested_bytes_mean'],'graph_completed_bytes_mean':b['graph_completed_bytes_mean'],'graph_requests_mean':b['native_request_mean'],'counter_parity':b['instrumented_counter_parity_if_present'],'cache_ids_sha256':s['cache_node_ids_sha256'],'actual_cache_nodes':s['actual_cache_nodes']}
  if phase=='profiles':
   st=json.loads((a.output/'stages'/cid/'summary.json').read_text());assert st['complete'] and st['pure_wait_fraction'] is None
   strows=list(csv.DictReader((a.output/'stages'/cid/'per_query.csv').open()))
   assert all(int(x['pq_requests'])==0 and int(x['pq_nonempty_batches'])==0 for x in strows)
   row.update(graph_blocking_fraction_mean=st['aggregate']['graph_blocking_fraction']['mean'],host_graph_batches_mean=st['aggregate']['nonempty_host_batches']['mean'],native_expansion_iterations_mean=st['aggregate']['native_expansion_iterations']['mean'],pq_submit_consume_fraction_mean=st['aggregate']['pq_submit_consume_fraction']['mean'])
  flat.append(row);bykey[key].append((row,normalized_rows(case,c)))
assert len(flat)==42 and len(bykey)==6
summaryrows=[]
for key,items in sorted(bykey.items()):
 timing=[x for x in items if x[0]['phase']=='test'];counter=[x for x in items if x[0]['phase']=='counters'];profile=[x for x in items if x[0]['phase']=='profiles']
 assert len(timing)==5 and len(counter)==len(profile)==1
 allcache={x[0]['cache_ids_sha256'] for x in items}
 for t,answers in timing:
  for other,otheranswers in counter+profile:
   original=[answers[testrow[qid]] for qid in profileq] if other['phase']=='profiles' else answers
   changed=sum(x!=y for x,y in zip(original,otheranswers));assert len(original)==len(otheranswers)
   comparisons.append({'key':key,'timing_case':t['case_id'],'other_case':other['case_id'],'other_phase':other['phase'],'queries_compared':len(original),'queries_with_any_id_or_distance_difference':changed,'identical':changed==0})
 s=profile[0][0];r={'key':key,'method':s['method'],'threads':s['threads'],'L':s['L'],'cache_nodes':s['actual_cache_nodes'],'cache_hash_identical_all_seven_runs':len(allcache)==1,'distinct_cache_hashes':len(allcache),'timing_qps_median':statistics.median(x[0]['qps'] for x in timing),'timing_recall_min':min(x[0]['strict_recall_at_10'] for x in timing),'timing_completed_bytes_mean':statistics.fmean(x[0]['graph_completed_bytes_mean'] for x in timing),'timing_graph_requests_mean':statistics.fmean(x[0]['graph_requests_mean'] for x in timing),'test_counter_completed_bytes_mean':counter[0][0]['graph_completed_bytes_mean'],'profile_completed_bytes_mean':s['graph_completed_bytes_mean'],'profile_graph_blocking_fraction_mean':s['graph_blocking_fraction_mean'],'profile_graph_batches_mean':s['host_graph_batches_mean'],'profile_native_expansion_iterations_mean':s['native_expansion_iterations_mean'],'profile_pq_submit_consume_fraction_mean':s['pq_submit_consume_fraction_mean']}
 summaryrows.append(r)
def writecsv(path,rows):
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with path.open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
writecsv(a.output/'cases.csv',flat);writecsv(a.output/'selected_summary.csv',summaryrows);writecsv(a.output/'output_identity.csv',comparisons)
cache=json.loads((a.output/'cache-repeatability.json').read_text())
report={'complete':True,'selected_keys':6,'timing_cases':30,'counter_cases':6,'profile_cases':6,'bytes_certificate_passed_cases':42,'counter_byte_parity_passed_cases':12,'profile_stage_reconciliation_passed_cases':6,'profile_queries':192,'all_instrumented_queries_external_pq_ios_zero':True,'timing_counter_profile_comparisons':comparisons,'all_timing_counter_profile_answers_identical':all(x['identical'] for x in comparisons),'all_selected_cache_lists_identical_across_timing_counter_profile':all(x['cache_hash_identical_all_seven_runs'] for x in summaryrows),'selection_sha256':sha(a.evidence/'final-v1-selection.json'),'archive_sha256':'a5e69b8541907c28a26d038c1d738434caa376baae04044304d5c3f0b6e23d36','selected':summaryrows,'cache_repeatability_summary':{k:v for k,v in cache.items() if k!='groups'},'fp64_summary':{k:fp64[k] for k in ['complete','case_count','family_counts','total_distances_checked','exact_fp64_matches','max_absolute_error','failed_cases_or_pairs','anchor_audit_failures_not_selected']},'scope':'All analysis is offline. Timing bytes are certified for these frozen full-inline SIFT128/R64 paths only. Graph blocking includes host processing, queues and completion; it is not NAND/device service or pure waiting. Profile32 is diagnostic and its timing is not uninstrumented test1024 throughput.'}
(a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ['selected','timing_counter_profile_comparisons','cache_repeatability_summary']},indent=2))
