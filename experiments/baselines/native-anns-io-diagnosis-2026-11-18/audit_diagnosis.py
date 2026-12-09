"""Independent artifact audit; remote CPU only, no native/GPU imports."""
import argparse,hashlib,json,socket,struct
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
ap=argparse.ArgumentParser();ap.add_argument('--prefix',required=True);a=ap.parse_args()
r=Path(__file__).resolve().parent;old=Path('/home/kexin/native-anns-timeline-20261118')
load=lambda p:json.loads(p.read_text())
s=load(r/(a.prefix+'_summary.json'));plan=load(r/(a.prefix+'_plan.json'));assert s['complete'];assert len(s['results'])==len(plan['cases'])
identity_keys=('candidate_position_sha256','page_key_sha256','output_ids','output_distances')
refs={}
for p in (old/'screen8_v1_a1_w16_g0/results.json',old/'quality8_v1_quality/results.json'):
 if not p.exists():
  p=next(old.glob('screen8_v1_*/results.json'))
 for x in load(p)['rows']:refs[x['qid']]=tuple(x[k] for k in identity_keys)
gt=open('/data/bigann1b-gate/gt.bin','rb')
keys=['arrival_ns','admit_ns','producer_start_ns','route_done_ns','candidate_ready_ns','candidate_export_done_ns','descriptor_done_ns','io_submit_ns','io_thread_start_ns','io_return_ns','gather_done_ns','consumer_enqueue_ns','consumer_start_ns','consumer_gpu_done_ns','done_ns']
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def peak(ev,mask=None):
 if mask is not None:ev=ev[mask]
 points=sorted([(int(x['read_begin_ns']),1) for x in ev]+[(int(x['read_end_ns']),-1) for x in ev]);n=mx=0
 for _,v in points:n+=v;mx=max(mx,n);assert n>=0
 assert n==0;return mx
out=[];common_reallocation_state=None
for compact,case in zip(s['results'],plan['cases']):
 tag=compact['tag'];p=r/tag;j=load(p/'results.json');m=load(p/'manifest.json');cfg=m['args'];phase=m['run_phase'] if 'run_phase' in m else plan['args']['phase']
 assert j['complete'];assert all(cfg[k]==v for k,v in case['config'].items());assert len(j['rows'])==j['requests']==j['window']['total'];assert len({x['rid'] for x in j['rows']})==j['requests'];assert all(x['success'] for x in j['rows'])
 assert cfg['verify']==0 or phase in ('smoke','regsmoke');assert j['cpu_reference_queries']==cfg['verify'];assert all(x.get('cpu_reference_equal') is True for x in j['rows'][:cfg['verify']]);assert m['io_worker_buffer_cap_bytes']==cfg['inflight']*256*4096;assert m['cache_cap_bytes']==cfg['cache_mb']*2**20;assert m['allocation_active_slots']==8
 if 'io_resources' in m:
  res=m['io_resources'];assert res['backend']==cfg['backend'];assert res['buffer_bytes']==m['io_worker_buffer_cap_bytes'];assert res['registered_files']==(2 if cfg['backend']>=3 else 0);assert res['registered_buffers']==(cfg['inflight'] if cfg['backend']>=4 else 0);assert res['registered_buffer_bytes']==(res['buffer_bytes'] if cfg['backend']>=4 else 0);assert res['kernel_extra_bytes'] is None;assert res['ring_mapping_page_bytes']>=res['ring_mapping_bytes'];assert res['register_wall_ns']<=res['setup_wall_ns'];assert res['registered_buffer_bytes']<=res['memlock_soft']
  if cfg['backend']>=2:assert res['sq_entries']>=cfg['inflight'] and res['cq_entries']>=res['sq_entries'] and res['ring_mapping_bytes']>0
 assert any(Path(k).name=='raw_uring.hpp' for k in m['source_sha256'])
 if m.get('experiment_kind') in ('cache_read_slot_reallocation','cache_read_slot_reallocation_open'):
  ledger=m['reallocation_ledger'];assert cfg['backend']==4;assert ledger['native_cache_plus_read_buffer_cap_bytes']==1056*2**20==m['cache_cap_bytes']+m['io_worker_buffer_cap_bytes'];assert ledger['native_cache_budget_bytes']==m['cache_cap_bytes'];assert ledger['read_buffer_bytes']==m['io_worker_buffer_cap_bytes'];assert ledger['actual_native_ring_threads']==ledger['observed_native_ring_threads']==2;assert ledger['preallocated_host_slots']==8;assert ledger['python_io_caller_pool_max_workers']==8;assert ledger['native_api_workers_argument']==cfg['workers']==cfg['inflight'];assert ledger['ring_mapping_page_bytes']==m['io_resources']['ring_mapping_page_bytes'];assert ledger['kernel_extra_bytes'] is None
  state=(m['host_slot_bytes'],m['serving_memory'],m['memory'])
  if common_reallocation_state is None:common_reallocation_state=state
  assert state==common_reallocation_state,'fixed host/GPU state changed across reallocation'
 for src,hs in m['source_sha256'].items():assert hashfile(r/(a.prefix+'_init/source')/Path(src).name)==hs
 assert m['driver_sha256']==plan['driver_sha256']
 snapshot=r/(a.prefix+'_init/source');driver_name=plan.get('driver_file')
 if driver_name:assert hashfile(snapshot/Path(driver_name).name)==m['driver_sha256']
 else:assert any(hashfile(src)==m['driver_sha256'] for src in snapshot.glob('*.py')),'declared driver hash missing from source snapshot'
 if 'helper_driver_sha256' in m:
  assert m['helper_driver_sha256']==plan['helper_driver_sha256']==hashfile(snapshot/'run_reallocate.py')
 rows=j['rows'];rr={x['rid']:x for x in rows};hits=0
 for x in rows:
  assert all(x[u]<=x[v] for u,v in zip(keys,keys[1:]));assert tuple(x[k] for k in identity_keys)==refs[x['qid']],(tag,x['qid'],'identity')
  gt.seek(8+x['qid']*400);truth=set(struct.unpack('<10I',gt.read(40)));h=sum(i in truth for i in x['output_ids']);assert h==x['hits'];hits+=h
  assert x['io_stats']['error']==0;assert x['io_stats']['pages']==x['page_count'];assert x['io_stats']['cache_entries']<=x['io_stats']['cache_capacity'];assert x['io_stats']['cache_capacity']*4160<=m['cache_cap_bytes']
 assert abs(hits/(10*len(rows))-j['recall_at10'])<1e-12;assert abs(np.mean([x['hits']>=9 for x in rows])-j['fraction_recall_ge_09'])<1e-12
 assert sum(x['io_stats']['read_bytes'] for x in rows)==j['io']['read_bytes'];w=j['window'];nwin=sum(w['start_ns']<=x['done_ns']<w['end_ns'] for x in rows);assert nwin==j['completed_in_window'];assert abs(nwin/((w['end_ns']-w['start_ns'])/1e9)-j['window_qps'])<1e-9
 lat=np.array([(x['done_ns']-x['arrival_ns'])/1e6 for x in rows]);assert abs(lat.mean()-j['latency_ms']['mean'])<1e-6;assert abs(np.quantile(lat,.99)-j['latency_ms']['p99'])<1e-6
 prof=[x['rid'] for x in rows if x['io_telemetry'] is not None];expected=[x['rid'] for x in rows if x['rid']<16 or x['rid']%32==0][:96] if cfg['profile'] else [];assert prof==expected;assert j['native_diagnostics']['profiled_rids']==prof
 z=np.load(p/'native_detail.npz');rid=z['rids'];d=z['details'];e=z['events'];assert len(rid)==len(d)==len(e)==j['native_diagnostics']['extents'];assert set(map(int,rid))<=set(prof)
 assert np.all(d['backend']==cfg['backend']);assert np.all(d['buffer_slot']<cfg['inflight']);assert np.all(e['disk']<2);assert np.all(e['length_pages']<=cfg['extent']);assert np.all(e['requested_pages']<=e['length_pages'])
 for left,right in ((d['eligible_ns'],d['admitted_ns']),(d['admitted_ns'],e['start_ns']),(e['start_ns'],e['read_begin_ns']),(e['read_begin_ns'],e['read_end_ns']),(e['read_end_ns'],e['copy_end_ns'])):assert np.all(left<=right)
 assert np.array_equal(e['enqueue_ns'],d['eligible_ns']);assert np.array_equal(e['read_end_ns'],d['completion_observed_ns'])
 for qid in prof:
  x=rr[qid];sel=rid==qid;es=e[sel];ds=d[sel];t=x['io_telemetry'];assert len(es)==x['io_stats']['extents']==t['details_written']==x['io_stats']['events_written'];assert int(es['length_pages'].sum())*4096==x['io_stats']['read_bytes'];assert int(es['requested_pages'].sum())+x['io_stats']['hits']==x['page_count']
  assert t['backend']==cfg['backend'] and t['inflight_limit']==cfg['inflight'] and t['worker_budget']==cfg['workers'];assert t['actual_threads']==(2 if cfg['backend']>=2 else cfg['inflight']);assert t['buffer_bytes']==m['io_worker_buffer_cap_bytes']
  assert np.all(es['enqueue_ns']>=x['io_stats']['start_ns']) and np.all(es['copy_end_ns']<=x['io_stats']['done_ns']);assert t['credit_wait_wall_ns']<=t['submit_wall_ns'];assert t['credit_wait_cpu_ns']<=t['submit_cpu_ns']
  assert t['build_cpu_ns']+t['submit_cpu_ns']+t['drain_wait_cpu_ns']<=t['caller_cpu_ns']+10000
  assert np.all(ds['queue_depth_at_admit']<4*(cfg['inflight'] if cfg['backend']==0 else cfg['inflight']//2))
  if cfg['backend']>=2:
   assert np.all(ds['read_cpu_ns']==0) and np.all(ds['read_syscall_calls']==0);assert np.all(ds['submit_batch_size']>=1) and np.all(ds['submit_batch_size']<=cfg['inflight']//2)
  else:
   assert np.all(ds['read_syscall_calls']>=1);assert np.all(ds['submit_batch_size']==1);assert np.all(ds['submit_cpu_share_ns']==0) and np.all(ds['reap_cpu_share_ns']==0)
 for slot in range(cfg['inflight']):
  es=e[d['buffer_slot']==slot];es=es[np.argsort(es['read_begin_ns'])];assert np.all(es['copy_end_ns'][:-1]<=es['read_begin_ns'][1:]),(tag,slot,'buffer reused early')
 pe=peak(e);assert pe<=cfg['inflight'];perdisk=[peak(e,e['disk']==i) for i in (0,1)]
 if cfg['backend']:
  assert all(v<=cfg['inflight']//2 for v in perdisk);assert np.all(d['buffer_slot'][e['disk']==0]<cfg['inflight']//2);assert np.all(d['buffer_slot'][e['disk']==1]>=cfg['inflight']//2)
 denom=max(1,len(prof));diag=j['native_diagnostics']
 for k,v in diag['thread_cpu_ms_per_sampled_query'].items():assert abs(sum(rr[x]['io_telemetry'][k] for x in prof)/denom/1e6-v)<1e-9
 for k,v in diag['worker_cpu_ms_per_sampled_query'].items():assert abs(float(d[k].sum())/denom/1e6-v)<1e-9
 for k,v in j['host_stage_cpu_ms_per_query'].items():assert abs(sum(x[k] for x in rows)/len(rows)/1e6-v)<1e-9
 pCPU=w['process_cpu']['user_s']+w['process_cpu']['system_s'];sampleCPU=(sum(rr[x]['io_telemetry']['caller_cpu_ns'] for x in prof)+sum(int(d[k].sum()) for k in ('read_cpu_ns','copy_cpu_ns','cache_put_cpu_ns','submit_cpu_share_ns','reap_cpu_share_ns')))/1e9
 assert sampleCPU<=pCPU+.02;assert all(v['user_s']>=-1e-9 and v['system_s']>=-1e-9 for v in w['thread_cpu'].values())
 nativeThreadCPU=sum(v['user_s']+v['system_s'] for v in w['thread_cpu'].values() if v['name'].startswith(('ioS','ioD','ioU')))
 out.append(dict(tag=tag,config=cfg,phase=phase,qps=j['window_qps'],p99_ms=j['latency_ms']['p99'],recall=j['recall_at10'],cpu_reference_queries=j['cpu_reference_queries'],process_cpu_s=pCPU,native_thread_cpu_s=nativeThreadCPU,sampled_native_cpu_s=sampleCPU,profiled_queries=len(prof),profiled_extents=len(e),observed_sampled_peak_reads=pe,per_disk_sampled_peak_reads=perdisk,io_mean_ms=j['stages']['io']['mean_ms'],sampled_native_diagnostics=diag,read_bytes=j['io']['read_bytes'],cache_hits=j['io']['cache_hits'],page_requests=j['io']['page_requests'],results_sha256=hashfile(p/'results.json'),detail_sha256=hashfile(p/'native_detail.npz')))
result=dict(complete=True,all_checks_pass=True,prefix=a.prefix,cases=len(out),rows=out,scope='Independent CPU-only artifact check against original same-qid screen/quality identity. Sampled reads only; observed peak lower bound on whole-run concurrency. Buffer ownership and cap checked on sampled data and implementation. CPU samples are not the whole cohort; nested caller/submit/credit counters must not be added. Process CPU excludes other kernel threads. No causal media/controller conclusion.')
(r/(a.prefix+'_independent_audit.json')).write_text(json.dumps(result,indent=2))
for x in out:print(x['tag'],round(x['qps'],3),round(x['p99_ms'],2),'CPU',round(x['process_cpu_s'],3),'peak',x['observed_sampled_peak_reads'],x['per_disk_sampled_peak_reads'])
print('AUDIT COMPLETE',len(out))
