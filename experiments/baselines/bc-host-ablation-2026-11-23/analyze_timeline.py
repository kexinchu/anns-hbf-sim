#!/usr/bin/env python3
"""Audit and summarize host causal traces; never infer NAND/bank/device idleness."""
import argparse,json,statistics,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
cfg=json.loads((a.case/'configuration.json').read_text());L=cfg['L'];source=a.case/f'native.L{L}.jsonl';rows=[json.loads(x) for x in source.read_text().splitlines()]
def dist(xs):
 if not xs:return dict(n=0)
 xs=sorted(xs)
 def pct(q):
  x=(len(xs)-1)*q;i=int(x);return xs[i]+(x-i)*(xs[min(i+1,len(xs)-1)]-xs[i])
 return dict(n=len(xs),mean_ns=statistics.mean(xs),p50_ns=pct(.5),p95_ns=pct(.95),p99_ns=pct(.99),max_ns=xs[-1])
selection=[];submission=[];response=[];promotion=[];consumption=[];cachecopy=[];queries=[];maxerr=0
for row in rows:
 hr=row['host_reads'];ev=row['host_events']
 if not hr:continue
 assert len(hr)==row['request_count']==row['host_hits']+row['host_misses']==row['completed_observed']
 born={};consumed={};expanded_end={};sample_counts=[]
 assert all(ev[i][0]<=ev[i+1][0] for i in range(len(ev)-1))
 for ns,k,node,x,y,z,w in ev:
  if k==1:
   assert node not in born;born[node]=(ns,x)
  if k==4:
   assert node not in consumed;consumed[node]=ns
  if k==6:expanded_end[node]=ns
  if k==7:sample_counts.append(dict(ns=ns,window=node,eligible_unread=x,host_not_finished=y,fifo_population=z,staged=w))
 bynode={};qprom=[];qresp=[]
 for node,offset,length,sel,sb,se,cq,pub,hit in hr:
  assert node not in bynode and node in born and born[node][0]<=sel
  assert length==4096 and offset%4096==0 and sel<=sb<=se<=pub
  if hit:assert sb<=cq<=se;cachecopy.append(cq-sb)
  else:
   assert se<=cq<=pub
   response.append(cq-se);qresp.append(cq-se)
  bynode[node]=(pub,hit)
  selection.append(sb-sel);submission.append(se-sb);promotion.append(pub-cq);qprom.append(pub-cq)
  if node in consumed:
   assert pub<=consumed[node];consumption.append(consumed[node]-pub)
 assert set(row['ids'])<=set(consumed)<=set(bynode)
 for node,(ns,parent) in born.items():
  if parent!=4294967295:assert parent in consumed and consumed[parent]<=ns
 queries.append(dict(query=row['query_row'],reads=len(hr),misses=row['host_misses'],hits=row['host_hits'],consumed=len(consumed),unconsumed=len(hr)-len(consumed),promotion=dist(qprom),response_observation=dist(qresp),eligibility_samples=len(sample_counts),samples_with_unread_and_no_host_pending=sum(s['eligible_unread']>0 and s['host_not_finished']==0 for s in sample_counts)))
result=dict(scope='Native CPU/NVMe host timeline. CQE time is first userspace observation, NOT hardware completion. Zero host pending does not establish device/bank idle. Eligibility is sampled algorithm-pool flags, may include cache hits; sample counts are not durations. Per-request overlapping spans cannot be added into batch wall time. Discovery is first discovery, not full decision DAG.',config=cfg,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),queries=queries,selected_to_submit_call=dist(selection),submit_call=dist(submission),miss_submit_return_to_cqe_observation=dist(response),cqe_or_cachecopy_to_publication=dist(promotion),publication_to_consumption=dist(consumption),cache_copy_path=dist(cachecopy),all_invariants_pass=True)
a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['cqe_or_cachecopy_to_publication','miss_submit_return_to_cqe_observation','all_invariants_pass']},indent=2))
