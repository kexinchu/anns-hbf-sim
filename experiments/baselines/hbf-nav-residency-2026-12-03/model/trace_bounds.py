#!/usr/bin/env python3
"""Remote-only fixed-delivery HBF work bounds; deliberately does not predict E2E."""
import argparse,bisect,csv,hashlib,json,socket
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
PAGE=4096

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def raw_intervals(path,rep):
 out=defaultdict(list);pending={}
 if path is None or not path.exists():return None
 with path.open() as f:
  for r in csv.reader(f):
   if len(r)!=6:raise ValueError('Bad phase trace row')
   rr,c,q,n,event,t=r;rr,c,q,n,t=map(int,[rr,c,q,n,t])
   if rr!=rep:continue
   if event=='deferred_raw_begin':
    if c in pending:raise ValueError('Overlapping raw phases in a context')
    pending[c]=(t,q,n)
   elif event=='deferred_raw_complete_observed':
    if c not in pending:raise ValueError('Raw completion lacks begin')
    begin,q0,n0=pending.pop(c)
    if (q,n)!=(q0,n0) or t<begin:raise ValueError('Raw phase mismatch')
    out[c].append((begin,t,q,n))
 if pending:raise ValueError('Unfinished raw phase')
 for rows in out.values():
  rows.sort()
  if any(b[0]<a[1] for a,b in zip(rows,rows[1:])):raise ValueError('Context raw phase overlap')
 return out

def classify_raw(req,intervals):
 if intervals is None:return None
 c,q,t=req['context'],req['query'],req['ready_ns'];rows=intervals.get(c,[])
 i=bisect.bisect_right([r[0] for r in rows],t)-1
 if i<0 or t>rows[i][1]:return False
 _,_,base,n=rows[i]
 if not base<=q<base+n:raise ValueError('Raw request outside context query group')
 return True

def read_case(case,rep,nodes):
 config=json.loads((case/'config.json').read_text());env=config['environment'];cmd=config['command'];count=int(cmd[5]);offset=int(cmd[4])
 if env.get('BC_RAW_FBIN'):raise ValueError('This version only supports canonical one-record/page backing; packed raw is a different namespace')
 gate=json.loads((case/'gate.json').read_text())
 if gate.get('packed_raw_backing_bytes',0)!=0 or gate['backing_index_bytes']!=(nodes+1)*PAGE:raise ValueError('Canonical record-page backing identity failed')
 status_path=case/'status.json'
 if status_path.exists():
  status=json.loads(status_path.read_text())
  if not status.get('complete') or status.get('invalid_reason') or status.get('exit_code')!=0:raise ValueError('Case incomplete/invalid')
 prefix=Path(cmd[-1]);ids=np.fromfile(str(prefix)+f'.rep{rep}.ids',dtype='<i4')
 if len(ids)!=count*10 or np.any(ids<0) or np.any(ids>=nodes):raise ValueError('Missing/invalid complete returned payload')
 trace=Path(env.get('BC_GATE_TRACE',case/'trace.csv'));phase=Path(env['BC_PHASE_TRACE']) if env.get('BC_PHASE_TRACE') else None
 intervals=raw_intervals(phase,rep);requests={};physical_all_reps=0;ordinal=0
 with trace.open() as f:
  for r in csv.DictReader(f):
   event=r['event'];rr=int(r['rep'])
   if event=='host_copy_done':physical_all_reps+=1
   if rr!=rep:continue
   key=int(r['request']);node=int(r['node']);q=int(r['query']);c=int(r['context']);parent=int(r['parent_request']);t=int(r['monotonic_ns'])
   if not 0<=node<nodes or not 0<=q<count:raise ValueError('Trace node/query outside requested slice')
   if event=='request_ready_enqueue':
    if key in requests:raise ValueError('Duplicate request-ready event')
    requests[key]=dict(node=node,query=q,context=c,parent=parent,ready_ns=t,ordinal=ordinal,copied=False,hit=None);ordinal+=1
   if key not in requests:raise ValueError('Event preceding request-ready')
   z=requests[key]
   if (z['node'],z['query'],z['context'],z['parent'])!=(node,q,c,parent):raise ValueError('Request identity changed')
   if event=='host_copy_done':
    if z['copied'] or z['hit'] is not None:raise ValueError('Duplicate copy or hit plus copy')
    z['copied']=True
   elif event in ['gpu_cache_hit','gpu_adjacency_cache_hit']:
    if z['copied']:raise ValueError('Cache-hit request also copied')
    z['hit']=event
 expected_all=int(gate['requests'])+int(gate.get('deferred_raw_requests',0))
 if physical_all_reps!=expected_all or physical_all_reps*PAGE!=int(gate['host_copy_bytes'])+int(gate.get('deferred_raw_bytes',0)):raise ValueError('Physical-copy trace does not match aggregate endpoint counters')
 navs=json.loads((case/'nav.json').read_text())['repetitions'];navs=[x for x in navs if x['rep']==rep]
 if len(navs)!=1:raise ValueError('Navigation statistics repetition missing')
 nav=navs[0]
 if nav['navigation_node_requests']!=sum(nav[k] for k in ['external_node_requests','adjacency_hits','record_page_hits','full_resident_hits']):raise ValueError('Navigation counter conservation failed')
 nav_ids=set();classification='phase labels' if intervals is not None else 'parent-chain reconstruction, verified against navigation counters'
 if intervals is not None:
  nav_ids={k for k,z in requests.items() if not classify_raw(z,intervals)}
 else:
  # Raw requests have parent=0; navigation chains link each request to its predecessor.
  for k,z in requests.items():
   if z['parent']:
    parent=z['parent']
    if parent not in requests or requests[parent]['query']!=z['query']:raise ValueError('Broken same-query parent chain')
    nav_ids.add(k);nav_ids.add(parent)
 expected_traced_nav=nav['navigation_node_requests']-nav['full_resident_hits']
 nav_complete=len(nav_ids)==expected_traced_nav and sum(requests[k]['copied'] for k in nav_ids)==nav['external_node_requests']
 if intervals is not None and not nav_complete:raise ValueError('Phase classification disagrees with navigation counters')
 delivery=[z for z in requests.values() if z['copied']];delivery.sort(key=lambda x:x['ordinal'])
 # Physical record page zero is the index header, not a queried record.
 pages=np.fromiter((z['node']+1 for z in delivery),dtype=np.uint32,count=len(delivery))
 perquery=np.zeros(count,dtype=np.uint64)
 if nav_complete:
  for k in nav_ids:
   if requests[k]['copied']:perquery[requests[k]['query']]+=1
 waves=Path(env.get('BC_NAV_WAVE_TRACE',case/'waves.csv'));groups=defaultdict(lambda:dict(host_waves=0,external_waves=0,logical_requests=0,external_requests=0))
 if waves.exists():
  with waves.open() as f:
   for r in csv.reader(f):
    if len(r)!=10:raise ValueError('Bad wave trace row')
    rr,c,q,n,step,active,miss,adj,record,full=map(int,r)
    if rr!=rep:continue
    if active!=miss+adj+record+full or miss>active:raise ValueError('Wave conservation failed')
    z=groups[(c,q,n)];z['host_waves']+=int(active>0);z['external_waves']+=int(miss>0);z['logical_requests']+=active;z['external_requests']+=miss
  if sum(x['external_requests'] for x in groups.values())!=nav['external_node_requests'] or sum(x['external_waves'] for x in groups.values())!=nav['nonempty_external_waves']:raise ValueError('Wave trace disagrees with per-repetition counters')
 deps=dict(classification=classification,per_query_navigation_misses_available=nav_complete,external_node_requests=nav['external_node_requests'],submitted_host_control_waves=nav['submitted_host_control_waves'],nonempty_external_waves=nav['nonempty_external_waves'],scope='Observed native demand waves; entry preload excluded; cache hits do not remove host handoffs; not hardware-critical-path timing')
 if nav_complete:deps.update(mean_navigation_misses_per_query=float(perquery.mean()),max_navigation_miss_chain=int(perquery.max(initial=0)))
 if groups:deps.update(max_group_external_waves=max(x['external_waves'] for x in groups.values()),mean_group_external_waves=float(np.mean([x['external_waves'] for x in groups.values()])),groups=[dict(context=k[0],query_local_start=k[1],count=k[2],**z) for k,z in groups.items()])
 metadata=dict(case=str(case),rep=rep,query_offset=offset,queries=count,driver_sha256=config['driver_sha256'],trace_sha256=sha(trace),phase_trace_sha256=sha(phase) if phase and phase.exists() else None,wave_sha256=sha(waves) if waves.exists() else None,physical_page_namespace='node ID + 1 in canonical 4KiB full-record index; navigation and terminal raw use the SAME page',observed_deliveries=len(pages),observed_unique_pages=int(len(np.unique(pages))),observed_delivery_bytes=len(pages)*PAGE,dependencies=deps)
 if nav_complete:metadata.update(navigation_deliveries=nav['external_node_requests'],terminal_deliveries=len(pages)-nav['external_node_requests'])
 return pages,metadata

def sense_order_stats(pages,banks,slots):
 delivery=np.bincount((pages.astype(np.uint64)%banks).astype(np.int64),minlength=banks).astype(np.uint64) if len(pages) else np.zeros(banks,dtype=np.uint64)
 unique=np.unique(pages);unique_by_bank=np.bincount((unique.astype(np.uint64)%banks).astype(np.int64),minlength=banks).astype(np.uint64)
 # Frozen per-bank FIFO request order. Two slots are caches, not a proved device pipeline.
 cache=[[] for _ in range(banks)];senses=np.zeros(banks,dtype=np.uint64);hits=0
 for p in pages:
  p=int(p);b=p%banks;cs=cache[b]
  if p in cs:cs.remove(p);cs.append(p);hits+=1
  else:
   senses[b]+=1
   if slots:
    if len(cs)==slots:cs.pop(0)
    cs.append(p)
 assert int(senses.sum())+hits==len(pages)
 return dict(delivery_count_by_bank=delivery,unique_by_bank=unique_by_bank,fixed_order_senses_by_bank=senses,fixed_order_hits=hits)

def analyze(pages,meta,banks_values,sense_values,bw,slots):
 rows=[];link_ms=len(pages)*PAGE/bw*1000
 for banks in banks_values:
  st=sense_order_stats(pages,banks,slots);d,u,s=st['delivery_count_by_bank'],st['unique_by_bank'],st['fixed_order_senses_by_bank']
  for tr in sense_values:
   cold=float(u.max(initial=0))*tr/1000
   warm=float(np.maximum(u.astype(np.int64)-slots,0).max(initial=0))*tr/1000
   fresh=float(d.max(initial=0))*tr/1000
   chain=meta['dependencies'].get('max_navigation_miss_chain',0)*tr/1000 if meta['dependencies']['per_query_navigation_misses_available'] else None
   rows.append(dict(banks=banks,sense_us=tr,bandwidth_Bps=bw,slots_per_bank=slots,fixed_delivery_link_work_lower_bound_ms=link_ms,cold_unique_page_sense_work_lower_bound_ms=cold,arbitrary_warm_initial_slots_sense_work_lower_bound_ms=warm,cold_device_work_lower_bound_ms=max(link_ms,cold),warm_device_work_lower_bound_ms=max(link_ms,warm),fixed_host_enqueue_order_lru_senses=int(s.sum()),fixed_host_enqueue_order_lru_hits=st['fixed_order_hits'],fixed_order_lru_sense_work_floor_ms=float(s.max(initial=0))*tr/1000,no_buffer_reuse_bank_work_floor_ms=fresh,no_buffer_reuse_demand_chain_floor_ms=chain,no_buffer_reuse_demand_only_floor_ms=max(link_ms,fresh,chain or 0)))
 return dict(evidence=meta,scenarios=rows,scope='Work lower bounds and frozen-order cache diagnostics ONLY; no HBF E2E, QPS, p99 or actual sense measurement',assumptions=['4KiB record-page sense unit; one serial sense engine per assumed bank; page modulo bank mapping','Delivery contract and cache-miss pages frozen to this arm actual trace; no new GPU cache, deduplication or cross-query multicast','Cold bound starts bank buffers empty once per selected repetition; warm bound grants up to slots arbitrary initial pages per bank','Fixed-order LRU replay preserves host-observed request order; another completion schedule may change ordering and hits','no_buffer_reuse fields additionally assume EVERY external request needs a fresh sense and no anticipatory read; they are not general lower bounds with bank reuse/prefetch','Demand-chain bound is a conservative fixed-controller chain count, not a complete GPU scheduling graph','GPU event stage totals can overlap across contexts and do not reconstruct per-round critical paths; no host timing is rescaled','Existing HBF simulator/device calibration gate remains closed'])

def main():
 if socket.gethostname().split('.')[0] not in ['cloudsys01','cloudsys02','kexin-server']:raise RuntimeError('Numerical analysis is remote-only')
 p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--rep',type=int,default=0);p.add_argument('--nodes',type=int,default=10004480);p.add_argument('--banks',default='128,512,4096');p.add_argument('--sense-us',default='0,3,12,30');p.add_argument('--bandwidth',type=float,default=3e12);p.add_argument('--slots',type=int,default=2);a=p.parse_args()
 if a.out.exists():raise RuntimeError('Refuse to overwrite analysis artifact')
 bv=[int(x) for x in a.banks.split(',')];sv=[float(x) for x in a.sense_us.split(',')]
 if min(bv)<=0 or min(sv)<0 or a.bandwidth<=0 or a.slots<0:raise ValueError('Invalid scenario parameters')
 pages,meta=read_case(a.case,a.rep,a.nodes);z=analyze(pages,meta,bv,sv,a.bandwidth,a.slots);z['analysis_source_sha256']=sha(Path(__file__));a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(z,indent=2));print(json.dumps(dict(case=str(a.case),deliveries=len(pages),scenarios=len(z['scenarios']),scope=z['scope'])))
if __name__=='__main__':main()
