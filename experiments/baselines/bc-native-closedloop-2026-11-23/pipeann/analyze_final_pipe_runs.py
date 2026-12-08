#!/usr/bin/env python3
"""Offline only: derive all frozen Pipe timing bytes and reconcile diagnostics."""
import csv,hashlib,json,statistics,subprocess,sys
from pathlib import Path
r=Path('/home/kec23008/bc-native-closedloop-20261123');p=r/'pipeann';out=r/'analysis-final-v1/pipeann';out.mkdir(exist_ok=False)
def read(f):return json.loads(f.read_text())
def rows(f):return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
def run(cmd,log):
 with log.open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
def opts(c):return {x:c['args'][i+1] for i,x in enumerate(c['args'][:-1]) if x.startswith('--')}
def dist(x):
 x=sorted(x)
 def q(p):
  z=p*(len(x)-1);i=int(z);return x[i]+(z-i)*(x[min(i+1,len(x)-1)]-x[i])
 return dict(n=len(x),mean=statistics.mean(x),min=min(x),p50=q(.5),p95=q(.95),max=max(x))
sel=read(r/'final-v1-selection.json');matrix=read(r/'final-v1-test.json');combined=[];perquery=[];profiles=[];diffrows=[]
for key,v in sel['selected'].items():
 if v['case']['family']!='pipeann':continue
 o=opts(v['case']);L=o['--L'];timing=[];base=[]
 for c in sorted([c for c in matrix['cases'] if c['features'].get('selected_key')==key],key=lambda c:c['features']['block']):
  d=r/'final-v1-test'/c['id'];dest=out/c['id'];run([sys.executable,str(p/'extract_timing_bytes.py'),'--run',str(d),'--output',str(dest)],out/(c['id']+'.log'))
  s=read(d/'summary.json');bs=read(dest/'summary.json');rr=rows(d/f'native.L{L}.jsonl');b=c['features']['block'];base.append((b,rr))
  timing.append(dict(block=b,qps=s['qps'],recall=s['recall_at_10'],bytes_per_query=bs['total_bytes']/bs['queries'],requests_per_query=bs['total_requests']/bs['queries']))
  for x in rows(dest/'per_query.jsonl'):perquery.append(dict(selected_key=key,arm='timing',block=b,**x))
 counter=r/'final-v1-counters'/('counter-'+key);cr=rows(counter/f'native.L{L}.jsonl');cs=read(counter/'summary.json');ccfg=read(counter/'configuration.json');assert ccfg['binary_sha256']==read(p/'CQE_GUARD_BUILD.json')['instrumented']['sha256'];assert len(cr)==1024
 for x in cr:
  assert x['requested_bytes']==x['completed_bytes']==x['native_ios']*4096 and x['request_count']==x['completed_observed']
  perquery.append(dict(selected_key=key,arm='counter',query_row=x['query_row'],native_ios=x['native_ios'],submitted_bytes=x['requested_bytes'],completed_bytes=x['completed_bytes']))
 differences=[]
 for b,rr in base:
  ds=[]
  for x,y in zip(rr,cr):
   assert x['query_row']==y['query_row'];z=dict(selected_key=key,block=b,query_row=x['query_row'],ordered_ids_equal=x['ids']==y['ids'],id_set_equal=set(x['ids'])==set(y['ids']),ordered_distances_equal=x['distances']==y['distances'],timing_bytes=x['native_ios']*4096,counter_bytes=y['requested_bytes']);ds.append(z);diffrows.append(z)
  differences.append(dict(block=b,queries=1024,ordered_ids_different=sum(not x['ordered_ids_equal'] for x in ds),id_sets_different=sum(not x['id_set_equal'] for x in ds),ordered_distances_different=sum(not x['ordered_distances_equal'] for x in ds),read_bytes_different=sum(x['timing_bytes']!=x['counter_bytes'] for x in ds)))
 prof=r/'final-v1-profiles'/('profile-'+key);pd=out/('profile-'+key);run([sys.executable,str(p/'analyze_profile_trace_v2.py'),'--input',str(prof/f'native.L{L}.jsonl'),'--configuration',str(prof/'configuration.json'),'--guard-manifest',str(p/'CQE_GUARD_BUILD.json'),'--require-complete-events','--output',str(pd)],out/('profile-'+key+'.log'))
 ps=read(prof/'summary.json');aud=read(pd/'summary.json');pr=rows(pd/'per_query.jsonl');req=rows(pd/'requests.jsonl');assert aud['queries_with_complete_events']==32 and aud['completion_length_guard_verified']
 for x in pr:profiles.append(dict(selected_key=key,**x))
 byte_sum=sum(x['bytes'] for x in req);nu=sum(x['issued_not_expanded_bytes'] for x in pr);rep=sum(x['repeated_page_bytes'] for x in pr)
 profile=dict(queries=32,actual_submitted_bytes=byte_sum,bytes_per_query=byte_sum/32,unique_pages_per_query=dist([x['unique_pages'] for x in pr]),repeated_bytes=rep,repeated_bytes_fraction=rep/byte_sum,issued_not_expanded_bytes=nu,issued_not_expanded_fraction=nu/byte_sum,issued_not_expanded_requests=sum(x['issued_not_expanded_count'] for x in pr),issued_max_discovery_parent_depth=dist([x['discovery_parent_depth']['issued']['max'] for x in pr]),max_host_observed_inflight=dist([x['inflight_host_observed']['max'] for x in pr]),native_time_weighted_inflight=sum(x['inflight_host_observed']['area_requests_us'] for x in pr)/sum(x['native_us'] for x in pr),per_query_native_time_weighted_inflight=dist([x['inflight_host_observed']['time_weighted_mean_over_native_call'] for x in pr]),issue_to_host_observed_completion_us=dist([x['issue_to_host_observed_completion_us'] for x in req]),profile_recall=ps['recall_at_10'],profile_qps_diagnostic_only=ps['qps'])
 tm=statistics.median(x['qps'] for x in timing)
 combined.append(dict(selected_key=key,cells=v['cells'],options=o,timing=timing,timing_qps_median=tm,timing_bytes_per_query_median=statistics.median(x['bytes_per_query'] for x in timing),counter=dict(qps=cs['qps'],recall=cs['recall_at_10'],bytes_per_query=sum(x['requested_bytes'] for x in cr)/1024,counter_qps_div_timing_median=cs['qps']/tm,observed_duration_ratio_vs_timing_median=tm/cs['qps'],scope='One later counter run versus5timing blocks; observed diagnostic cost/control-flow difference, not isolated instrumentation overhead.'),counter_vs_timing=differences,profile=profile))
result=dict(configurations=combined,scope='Eight frozen Pipe configs;40timing results use own native_ios bytes;8counter runs retain own outputs/counts;8profiles each32complete events verified. Profiles are a32query subset, not1024 throughput. First-discovery depth is not fullDAG; inflight is host observation; latencies are not device service. No new search executed.')
(out/'pipe-final-summary.json').write_text(json.dumps(result,indent=2)+'\n')
for name,data in [('timing-counter-per-query.jsonl',perquery),('profile-per-query.jsonl',profiles),('counter-timing-output-differences.jsonl',diffrows)]:
 (out/name).write_text(''.join(json.dumps(x)+'\n' for x in data))
flat=[]
for x in combined:
 for c in x['cells']:
  pr=x['profile'];flat.append(dict(key=x['selected_key'],threads=c['threads'],budget_mib=c['budget_mib'],target=c['target'],timing_qps_median=x['timing_qps_median'],timing_bytes_per_query=x['timing_bytes_per_query_median'],counter_qps=x['counter']['qps'],counter_duration_ratio=x['counter']['observed_duration_ratio_vs_timing_median'],profile_bytes_per_query=pr['bytes_per_query'],profile_depth_max_median=pr['issued_max_discovery_parent_depth']['p50'],profile_depth_max_max=pr['issued_max_discovery_parent_depth']['max'],profile_time_weighted_inflight=pr['native_time_weighted_inflight'],profile_max_inflight=pr['max_host_observed_inflight']['max'],profile_unexpanded_fraction=pr['issued_not_expanded_fraction'],profile_repeated_fraction=pr['repeated_bytes_fraction'],host_observed_read_p50_us=pr['issue_to_host_observed_completion_us']['p50'],host_observed_read_p95_us=pr['issue_to_host_observed_completion_us']['p95']))
with (out/'pipe-final-summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
print(json.dumps({'configs':len(combined),'timing_runs':sum(len(x['timing']) for x in combined),'profile_queries':len(profiles),'counter_timing_query_pairs':len(diffrows)}))
