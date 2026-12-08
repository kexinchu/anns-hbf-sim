#!/usr/bin/env python3
"""Descriptive host clock spans; no hardware-idleness inference."""
import argparse,collections,json,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists()
result=[]
for phase in ['profiles','fill-profiles']:
 for cp in sorted((a.root/phase).glob('*/configuration.json')):
  c=json.loads(cp.read_text());rows=[json.loads(x) for x in next(cp.parent.glob('native.L*.jsonl')).read_text().splitlines()]
  spans=collections.defaultdict(list);samples=collections.Counter()
  for r in rows:
   consumed={e[2]:e[0] for e in r['host_events'] if e[1]==4}
   for node,offset,length,selected,sb,se,cq,pub,hit in r['host_reads']:
    prefix='hit' if hit else 'miss'
    spans[prefix+'_selected_to_call_us'].append((sb-selected)/1000)
    spans[prefix+'_call_us'].append((se-sb)/1000)
    spans[prefix+'_ready_to_publish_us'].append((pub-cq)/1000)
    if not hit:spans['miss_submit_return_to_cqe_observed_us'].append((cq-se)/1000)
    if node in consumed:spans[prefix+'_publish_to_consume_us'].append((consumed[node]-pub)/1000)
   for ns,k,window,unread,pending,pop,staged in r['host_events']:
    if k==7:
     samples['changed_state_samples']+=1
     if unread and pending==0:samples['unread_no_host_pending']+=1
     if unread and pop<window:samples['unread_free_window']+=1
   spans['worker_start_offset_from_batch_us'].append(r['begin_us'])
   spans['query_call_us'].append(r['end_us']-r['begin_us'])
  result.append(dict(case=str(cp.parent.relative_to(a.root)),cache_pages=c['cache_pages'],completion_policy=c['early_promote'],fill_window=c.get('fill_window',0),queries=len(rows),samples=dict(samples),spans={k:dict(n=len(v),mean=statistics.mean(v),median=statistics.median(v),max=max(v)) for k,v in spans.items()}))
a.out.write_text(json.dumps(dict(scope='Diagnostic profiles, not randomized timing runs. Userspace CQE observation, not device completion. State-change sample counts are not time fractions or proof of device idleness. Worker offsets describe a closed batch, not online queueing.',cases=result),indent=2)+'\n')
print('Profile cases:',len(result))
