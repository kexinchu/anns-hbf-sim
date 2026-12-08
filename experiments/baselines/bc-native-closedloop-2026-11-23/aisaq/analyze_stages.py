#!/usr/bin/env python3
"""Reconcile native AiSAQ stage events with counters; no device-service inference."""
import argparse,array,ast,csv,hashlib,json,statistics,struct,sys
from collections import defaultdict
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def qids(p):
 with open(p,'rb') as f:
  assert f.read(6)==b'\x93NUMPY';v=f.read(2);n=struct.unpack('<H' if v[0]==1 else '<I',f.read(2 if v[0]==1 else 4))[0];meta=ast.literal_eval(f.read(n).decode());raw=f.read()
 assert not meta['fortran_order'] and len(meta['shape'])==1
 dtype=meta['descr'];code={'i8':'q','u8':'Q','i4':'i','u4':'I'}[dtype[1:]];a=array.array(code);a.frombytes(raw)
 if (dtype[0]=='>' and sys.byteorder=='little') or (dtype[0]=='<' and sys.byteorder=='big'):a.byteswap()
 assert len(a)==meta['shape'][0];return list(a)
def quantile(a,p):
 a=sorted(a);x=(len(a)-1)*p;i=int(x);j=min(i+1,len(a)-1);return a[i]+(a[j]-a[i])*(x-i)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--case',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--qids',type=Path);ap.add_argument('--require-completion-guards',action='store_true');a=ap.parse_args()
 config=json.loads((a.case/'config.json').read_text());L=int(config['args']['L']);prefix=a.case/f'results_{L}'
 paths={k:Path(str(prefix)+v) for k,v in {'stages':'_stages.csv','stats':'_bcstats.csv','wrapper':'_wrapper.csv'}.items()}
 stats={int(r['query_row']):r for r in csv.DictReader(paths['stats'].open())};wrappers={int(r['query_row']):r for r in csv.DictReader(paths['wrapper'].open())};events=defaultdict(list)
 for row in csv.DictReader(paths['stages'].open()):
  row={k:int(v) for k,v in row.items()};events[row['query_row']].append(row)
 assert set(events)==set(stats)==set(wrappers)
 original=qids(a.qids) if a.qids else None
 if original is not None:assert len(original)==len(stats)
 native_summary=json.loads((a.case/'summary.json').read_text())
 guarded=bool(native_summary.get('read_completion_guard'))
 if a.require_completion_guards:assert guarded and native_summary['complete']
 rows=[];intervals=[];errors=[]
 def require(ok,message):
  if not ok:errors.append(message)
 for qi in sorted(events):
  ev=sorted(events[qi],key=lambda e:e['sequence']);s=stats[qi]
  require([e['sequence'] for e in ev]==list(range(len(ev))),f'{qi}: sequence gap')
  require(ev[0]['kind']==0 and ev[-1]['kind']==6,f'{qi}: missing query boundary')
  require(all(ev[i]['steady_ns']<=ev[i+1]['steady_ns'] for i in range(len(ev)-1)),f'{qi}: backwards clock')
  start,end=ev[0]['steady_ns'],ev[-1]['steady_ns'];duration=end-start;assert duration>0
  i=1;graph=[];pq=[]
  while i<len(ev)-1:
   e=ev[i]
   if e['kind']==1:
    f=ev[i+1];require(f['kind']==2 and (e['requests'],e['bytes'])==(f['requests'],f['bytes']),f'{qi}: graph pair mismatch')
    require(e['requests']>0 and e['bytes']>0,f'{qi}: empty graph blocking batch')
    graph.append((e,f));i+=2
   elif e['kind']==3:
    f,g=ev[i+1:i+3];require(f['kind']==4 and g['kind']==5,f'{qi}: PQ triple mismatch')
    require((f['requests'],f['bytes'])==(g['requests'],g['bytes']),f'{qi}: PQ submitted/consumed metadata mismatch')
    require((f['requests']==0)==(f['bytes']==0),f'{qi}: PQ request/byte zero mismatch')
    pq.append((e,f,g));i+=3
   else:errors.append(f'{qi}: unexpected kind {e["kind"]}');break
  graph_ios=sum(x['requests'] for x,y in graph);graph_bytes=sum(x['bytes'] for x,y in graph)
  pq_ios=sum(y['requests'] for x,y,z in pq);pq_bytes=sum(y['bytes'] for x,y,z in pq);nonempty=[t for t in pq if t[1]['requests']>0]
  expected={'graph_stages':len(graph),'pq_stages':len(nonempty),'graph_ios':graph_ios,'pq_ios':pq_ios,'graph_bytes':graph_bytes,'pq_bytes':pq_bytes,'n_ios':graph_ios+pq_ios}
  for key,value in expected.items():require(int(s[key])==value,f'{qi}: {key} events={value} stats={s[key]}')
  graph_ns=sum(y['steady_ns']-x['steady_ns'] for x,y in graph)
  submit_ns=sum(y['steady_ns']-x['steady_ns'] for x,y,z in pq)
  consume_ns=sum(z['steady_ns']-y['steady_ns'] for x,y,z in pq)
  pq_nonempty_ns=sum(z['steady_ns']-x['steady_ns'] for x,y,z in nonempty)
  pq_cache_ns=sum(z['steady_ns']-x['steady_ns'] for x,y,z in pq if y['requests']==0)
  # Native observed graph and PQ calls are sequential within each query; verify this instead of assuming it.
  segments=sorted([(x['steady_ns'],y['steady_ns']) for x,y in graph]+[(x['steady_ns'],z['steady_ns']) for x,y,z in pq])
  require(all(segments[j][1]<=segments[j+1][0] for j in range(len(segments)-1)),f'{qi}: overlapping native stages')
  require(graph_ns+submit_ns+consume_ns<=duration,f'{qi}: stage intervals exceed query duration')
  row={'query_row':qi,'original_query_id':original[qi] if original else qi,'query_trace_ns':duration,'wrapper_ns':int(wrappers[qi]['wrapper_ns']),
   'graph_blocking_ns':graph_ns,'pq_submit_routine_ns':submit_ns,'pq_postsubmit_consume_ns':consume_ns,'pq_nonempty_submit_through_consume_ns':pq_nonempty_ns,'pq_cache_only_call_ns':pq_cache_ns,
   'outside_observed_calls_ns':duration-graph_ns-submit_ns-consume_ns,'graph_blocking_fraction':graph_ns/duration,'pq_submit_consume_fraction':(submit_ns+consume_ns)/duration,
   'nonempty_host_io_path_fraction_including_software_compute':(graph_ns+pq_nonempty_ns)/duration,'graph_batches':len(graph),'pq_nonempty_batches':len(nonempty),'pq_cache_only_calls':len(pq)-len(nonempty),
   'nonempty_host_batches':len(graph)+len(nonempty),'graph_requests':graph_ios,'pq_requests':pq_ios,'requested_bytes':graph_bytes+pq_bytes,'exact_completed_bytes_if_guarded':graph_bytes+pq_bytes if guarded else None,
   'native_hops':int(s['native_hops']),'native_expansion_iterations':int(s['iterations']),'native_io_us':float(s['io_us']),'native_cpu_us':float(s['cpu_us'])}
  rows.append(row)
  for e,f in graph:intervals.append({'query_row':qi,'kind':'graph_blocking','start_ns':e['steady_ns'],'submit_return_ns':None,'end_ns':f['steady_ns'],'requests':e['requests'],'bytes':e['bytes']})
  for e,f,g in pq:intervals.append({'query_row':qi,'kind':'pq_submit_consume' if f['requests'] else 'pq_cache_only','start_ns':e['steady_ns'],'submit_return_ns':f['steady_ns'],'end_ns':g['steady_ns'],'requests':f['requests'],'bytes':f['bytes']})
 assert not a.output.exists();a.output.mkdir(parents=True)
 for name,items in [('per_query.csv',rows),('intervals.csv',intervals)]:
  with (a.output/name).open('w') as f:
   writer=csv.DictWriter(f,fieldnames=list(items[0]) if items else []);writer.writeheader();writer.writerows(items)
 keys=['query_trace_ns','graph_blocking_fraction','pq_submit_consume_fraction','nonempty_host_io_path_fraction_including_software_compute','nonempty_host_batches','requested_bytes','native_expansion_iterations']
 aggregate={k:{'mean':statistics.fmean(r[k] for r in rows),'p50':quantile([r[k] for r in rows],.5),'p95':quantile([r[k] for r in rows],.95),'p99':quantile([r[k] for r in rows],.99)} for k in keys}
 report={'complete':not errors,'queries':len(rows),'errors':errors,'aggregate':aggregate,'completion_guarded':guarded,'pure_wait_fraction':None,
  'scope':'Native host-call intervals only. Graph blocking includes request processing, scheduling, queues and completion. PQ submit/consume includes cache/coalescing and incremental distance compute. Fractions are not pure device wait or NAND service; batches are not universal dependency DAG depth. No worker-admission/arrival queue timing.',
  'counter_reconciliation':'Every per-query graph/PQ request count, submitted bytes and nonempty batch count reconciled against bcstats; native expansion iterations and native_hops remain separately reported.',
  'inputs':{k:{'path':str(p),'sha256':sha(p)} for k,p in paths.items()},'binary_sha256':config['binary_sha256'],'analysis_sha256':sha(__file__)}
 (a.output/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return 0 if not errors else 1
if __name__=='__main__':sys.exit(main())
