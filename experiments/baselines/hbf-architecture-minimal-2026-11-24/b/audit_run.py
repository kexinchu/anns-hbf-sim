import argparse,csv,json,collections,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('prefix');p.add_argument('--gt',default='/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy');p.add_argument('--offset',type=int,required=True);p.add_argument('--trace');p.add_argument('--cache-out');p.add_argument('--delay-us',type=int,default=0);a=p.parse_args();r=Path(a.prefix);out={}
gt=np.load(a.gt,mmap_mode='r')
for f in sorted(r.parent.glob(r.name+'.rep*.ids')):
 x=np.fromfile(f,np.int32).reshape(-1,10);g=gt[a.offset:a.offset+len(x),:10];out[f.name]={'queries':len(x),'recall_at10':float(np.mean([len(set(xx)&set(yy))/10 for xx,yy in zip(x,g)])),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
if a.trace:
 events={};counts=collections.Counter();fail=[]
 summary_path=Path(str(r)+'.summary.json');summary=json.loads(summary_path.read_text()) if summary_path.exists() else {};packed=bool(summary.get('packed_raw_backing_bytes',0))
 for row in csv.DictReader(open(a.trace)):
  key=(int(row['rep']),int(row['request']));ev=events.setdefault(key,{'parent':int(row['parent_request']),'query':int(row['query']),'node':int(row['node'])});ev[row['event']]=int(row['monotonic_ns'])
  if row['event']=='request_ready_enqueue':counts[int(row['node'])]+=1
 for (rep,k),e in events.items():
  order=['request_ready_enqueue']+(['gpu_cache_hit'] if 'gpu_cache_hit' in e else ['host_copy_begin','host_copy_done'])+['host_visibility_granted','gpu_consume_submitted','gpu_consume_completion_observed']
  if any(t not in e for t in order) or any(e[x]>e[y] for x,y in zip(order,order[1:])):fail.append([rep,k,'event_order'])
  if 'host_copy_done' in e and e.get('host_visibility_granted',0)-e['host_copy_done']<a.delay_us*1000:fail.append([rep,k,'delay'])
  if e['parent'] and events[(rep,e['parent'])]['gpu_consume_completion_observed']>e['request_ready_enqueue']:fail.append([rep,k,'parent'])
 out['trace']={'requests':len(events),'distinct_node_representatives':len(counts),'distinct_logical_pages':len({n//2 if packed else n for n in counts}),'causal_failures':len(fail),'examples':fail[:5],'scope':'observed native batch boundaries; timestamps are host observations, not GPU instruction timestamps'}
 if a.cache_out:
  ids=np.array(sorted(counts,key=lambda n:(-counts[n],n)),np.uint32);ids.tofile(a.cache_out);out['cache_training']={'ids':str(a.cache_out),'unique_pages':len(ids),'sha256':hashlib.sha256(ids.tobytes()).hexdigest(),'query_offset':a.offset,'future_test_information':False}
print(json.dumps(out,indent=2));Path(str(r)+'.audit.json').write_text(json.dumps(out,indent=2)+'\n')
