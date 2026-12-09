from pathlib import Path
import json,hashlib,csv,collections,math
import numpy as np
P=Path(__file__).resolve().parents[1];G=np.load(P/'shared/exact_l2_ids.npy');out={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def recall(a,start):
 assert a.min()>=0 and a.max()<10004480 and all(len(set(x))==10 for x in a)
 return np.array([len(set(x)&set(y))/10 for x,y in zip(a,G[start:start+len(a)])])
D=P/'a/ninebit-evidence';d=D/'ninebit';f=json.loads((d/'frozen.json').read_text());assert sha(D/'rabitq_ninebit.cu')==f['driver_sha256'];t=json.loads((d/'tune-summary.json').read_text());assert len(t)==4
for r in t:
 stem=d/'validation_b9'/f'm{r["mode"]}_p{r["nprobe"]}_B128';a=np.fromfile(stem.with_suffix('.i64'),np.int64).reshape(512,10);rr=recall(a,0);assert abs(rr.mean()-r['recall'])<1e-12
 times=list(csv.DictReader(stem.with_suffix('.csv').open()));assert len(times)==8;assert abs(1024/(sum(float(x['wall_us']) for x in times)/1e6)-r['wall_qps'])<1e-7
best=max([r for r in t if r['recall']>=.965],key=lambda r:r['wall_qps']);assert best==f['chosen'];stem=d/'test_b9'/f'm{best["mode"]}_p{best["nprobe"]}_B128';a=np.fromfile(stem.with_suffix('.i64'),np.int64).reshape(4096,10);rr=recall(a,512);s=json.loads((d/'test-summary.json').read_text());assert abs(rr.mean()-s['recall_at10'])<1e-12 and np.array_equal(rr,np.load(d/'test-recall-perquery.npy'));times=list(csv.DictReader(stem.with_suffix('.csv').open()))
for r in s['results']:
 z=[x for x in times if int(x['repeat'])==r['repeat']];assert [int(x['lo']) for x in z]==list(range(0,4096,128));sec=sum(float(x['wall_us']) for x in z)/1e6;assert abs(sec-r['wall_seconds'])<1e-9
memory=int(s['memory_log'][0].split(',')[2]);assert memory<8*1024**3-64*1024**2
mon=[json.loads(x) for x in (d/'gpu-monitor.jsonl').read_text().splitlines()];children=json.loads((d/'child-pids.json').read_text());allowed={x['pid'] for x in children};target=json.loads((d/'gpu-monitor-summary.json').read_text())['target_uuid'];bad=[]
for x in mon:
 for line in x['compute_apps_csv'].splitlines():
  a=line.split(',')
  if a[0].strip()==target and int(a[1]) not in allowed:bad.append(line)
assert not bad and len(mon)==199 and all(x['returncode']==0 for x in children)
out['ninebit']={'last_pass_recall':float(rr.mean()),'timed_qps':[r['wall_qps'] for r in s['results']],'algorithm_peak_bytes':memory,'tune4_freeze_verified':True,'monitor_samples':len(mon),'unexpected_same_GPU_observed':bad,'source_sha':f['driver_sha256'],'limit':'Only final-pass IDs archived; per-pass timing separately verified. Monitoring is sampled, not uninterrupted ownership proof.'}
out['cagra']=[];S=P/'shared';source=sha(S/'cagra_endpoint.py');f=json.loads((S/'isolated_frozen.json').read_text());assert source==f['source_sha256'] and sha(S/'rate_limited_store.py')==f['gate_sha256'];gates=0;slacks=[]
for name in ('trained','no_device_cache','rate500MBps','qualityR128'):
 d=S/('isolated_'+name);c=json.loads((d/'config.json').read_text());s=json.loads((d/'summary.json').read_text());rows=[json.loads(x) for x in (d/'timeline.jsonl').read_text().splitlines()];assert len(s)==3 and len(rows)==96 and c['source_sha256']==source and c['ready_window']==128 and c['host_prefault']['major_faults']==0
 assert c['cache']['pinned_bytes']<=1024**3 and c['rank_training_queries']==[0,512];rec=[]
 for rep,r in enumerate(s):
  a=np.load(d/f'rep{rep}.ids.npy');assert a.shape==(4096,10);rr=recall(a,512);assert abs(rr.mean()-r['quality']['recall'])<1e-12 and rr.mean()>=.96
  ds=np.load(d/f'rep{rep}.dist.npy');cc=np.load(d/f'rep{rep}.candidates.npy');assert ds.shape==(4096,10) and np.isfinite(ds).all() and cc.shape==(4096,c['selected']['R']) and all(set(z).issubset(set(y)) for z,y in zip(a,cc))
  rs=[x for x in rows if x['rep']==rep];assert [x['query_begin'] for x in rs]==list(range(512,4608,128)) and all(x['query_count']==128 for x in rs)
  assert all(x['window_begin_ns']<=x['candidates_ready_ns']<=x['request_origin_ns']<=x['completed_ns'] for x in rs) and all(a['completed_ns']<=b['window_begin_ns'] for a,b in zip(rs,rs[1:]))
  sec=sum(x['service_ns'] for x in rs)/1e9;assert abs(sec-r['service_seconds'])<1e-10 and abs(4096/sec-r['service_qps'])<1e-7 and abs(4096/r['loop_seconds']-r['loop_qps'])<1e-7
  assert sum(x['transferred_bytes'] for x in rs)==r['actual_outer_bytes'] and r['memory']['peak']<=8*1024**3 and r['memory']['initial_context']==394067968 and r['major_faults']==0
  for x in rs:
   pages=np.unique(cc[x['query_begin']-512:x['query_begin']-512+128]//2);assert len(pages)==x['requested_pages'] and hashlib.sha256(pages.astype(np.int64).tobytes()).hexdigest()==x['request_sha256'];assert sum(z['bytes'] for z in x['chunks'])==x['transferred_bytes']==x['miss_pages']*4096
   if not x['miss_pages']:assert not x['chunks'] and x.get('gate_wait_host_ns',0)==0
   ideal=x['request_origin_ns'];previous=ideal
   for z in x['chunks']:
    assert z['host_gather_begin_ns']<=z['host_gather_end_ns']<=z['copy_submit_ns']<=z['gather_enqueued_ns']
    if name=='rate500MBps':
     ideal=max(ideal,z['copy_submit_ns'])+2*z['bytes'];begin=max(previous,z['copy_submit_ns']);end=begin+math.ceil(z['bytes']/500000000*1e9);assert z['virtual_link_begin_ns']==begin and z['virtual_link_end_ns']==end and z['visible_granted_host_ns']>=ideal and z['gather_enqueued_ns']>=z['visible_granted_host_ns'];previous=end;gates+=1;slacks.append(z['visible_granted_host_ns']-ideal)
  rec.append({'rep':rep,'recall':float(rr.mean()),'loop_qps':r['loop_qps'],'actual_outer_bytes':r['actual_outer_bytes'],'algorithm_peak_bytes':r['memory']['peak'],'initial_context_bytes':r['memory']['initial_context']})
 out['cagra'].append({'case':name,'rows':rec,'candidates_request_hashes_verified':True})
out['cagra_gate']={'chunks':gates,'all_integer_500MBps_deadlines_satisfied':True,'minimum_grant_slack_ns':min(slacks)}
mon=[json.loads(x) for x in (S/'isolated_gpu_samples.jsonl').read_text().splitlines()];apps={};other=[];orch=json.loads((S/'isolated_orchestrator.json').read_text())['pid']
for x in mon:
 for line in x['apps'].splitlines():
  a=line.split(',');pid=int(a[1]);r=apps.setdefault(pid,{'uuid':a[0].strip(),'samples':0,'parents':set(),'first_ns':x['time_ns'],'last_ns':x['time_ns']});r['samples']+=1;r['last_ns']=x['time_ns'];r['parents'].update(x['parents'].get(str(pid),[]))
for r in apps.values():r['parents']=sorted(r['parents'])
own=[(k,v) for k,v in apps.items() if v['uuid']==target];assert len(own)==6
primary=sorted(own,key=lambda x:x[1]['first_ns'])[:4];assert all(f'PPid:\t{orch}' in v['parents'] for k,v in primary)
others=[(k,v) for k,v in apps.items() if v['uuid']!=target]
out['isolated_monitor']={'samples':len(mon),'gpu1_processes':dict(own),'other_GPU_processes':dict(others),'primary4_direct_children_verified':True,'scope':'Six observed GPU1 workloads map to sequential four endpoint children then two profiler children. Other GPU activity overlaps qualityR128; do not claim whole-host exclusivity. Sampling cannot exclude short unsampled activity.'}
(P/'review/resident_isolated_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps({'ninebit_recall':out['ninebit']['last_pass_recall'],'cagra_passes':12,'cagra_query_outputs':49152,'gate':out['cagra_gate'],'monitor_samples':len(mon)}))
