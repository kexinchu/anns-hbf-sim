from pathlib import Path
import json,hashlib,math,csv,collections
import numpy as np
P=Path(__file__).resolve().parents[1];GT=np.load(P/'shared/exact_l2_ids.npy');report={'A':[],'B':[],'gate_failures':[],'source_limits':['No slot ID/consume-completion timestamp in A chunk trace: finite-slot lifecycle independently reviewed from source, not reconstructed dynamically.','Physical allocation snapshots are boundary observations, not continuous proof of exclusive GPU usage.']}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def recall(ids,start):
 assert ids.min()>=0 and ids.max()<10004480 and all(len(set(x))==10 for x in ids)
 return float(np.mean([len(set(a)&set(b))/10 for a,b in zip(ids,GT[start:start+len(ids)])]))
for f in sorted((P/'a/formal-evidence').rglob('summary.json')):
 d=f.parent;j=json.loads(f.read_text());c=json.loads((d/'config.json').read_text());assert j['complete'];start,count,reps=c['start'],c['count'],c['repeats'];aa=np.load(d/'answers.npy').reshape(reps,count,10);rows=[json.loads(x) for x in (d/'timeline.jsonl').read_text().splitlines()];initial=c['context_free'][1]-c['context_free'][0];checks=[]
 assert c['batch']==128 and c['store']['pinned_bytes']<=1024**3 and c['host_prefault']['enabled']
 for rep,s in enumerate(j['results']):
  rr=recall(aa[rep],start);assert abs(rr-s['recall_at10'])<1e-12
  times=[x for x in rows if x['rep']==rep];assert [x['lo'] for x in times]==list(range(start,start+count,128)) and all(x['hi']-x['lo']==128 for x in times)
  assert all(a['end_ns']<=b['begin_ns'] for a,b in zip(times,times[1:]));wall=sum(x['wall_s'] for x in times);assert abs(wall-s['service_seconds'])<1e-9 and abs(count/wall-s['service_qps'])<1e-7 and abs(count/s['loop_seconds']-s['loop_qps'])<1e-7
  assert sum(x['transferred_bytes'] for x in times)==s['actual_h2d_bytes'] and s['memory']['peak']<=8*1024**3
  chunks=0
  for x in times:
   assert x['transferred_bytes']==x['miss_pages']*4096 and x['requested_pages']==x['miss_pages']+x['hit_pages'] and sum(z['bytes'] for z in x['chunks'])==x['transferred_bytes'];prev=x['request_origin_ns'];cum=0
   if not x['miss_pages']:assert not x['chunks'] and x.get('gate_wait_host_ns',0)==0
   for z in x['chunks']:
    assert z['host_gather_begin_ns']<=z['host_gather_end_ns']<=z['copy_submit_ns']<=z['gather_enqueued_ns'] and z['bytes']==z['pages']*4096
    if c.get('visible_gbps',0):
     gate_hash=c['rate_gate_sha256'];old=gate_hash==sha(P/'review/rate_limited_store_116f_reconstructed.py');assert old or gate_hash==sha(P/'shared/rate_limited_store.py');rate=c['visible_gbps']*1e9;begin=max(prev,z['copy_submit_ns']);duration=(int if old else math.ceil)(z['bytes']/rate*1e9);end=begin+duration;assert duration>=z['bytes']/rate*1e9-1
     assert z['virtual_link_ready_ns']==z['copy_submit_ns'] and z['virtual_link_begin_ns']==begin and z['virtual_link_end_ns']==end and z['visible_not_before_ns']==end and z['visible_granted_host_ns']>=end and z['visible_granted_host_ns']<=z['gather_enqueued_ns'];prev=end;cum+=z['bytes'];assert z['visible_cumulative_bytes']==cum;chunks+=1
    else:assert 'virtual_link_end_ns' not in z
  m=s['memory'];free,total=m['cuda_free_total'];checks.append({'rep':rep,'recall':rr,'loop_qps':s['loop_qps'],'service_qps':s['service_qps'],'outer_bytes':s['actual_h2d_bytes'],'peak_bytes':m['peak'],'physical_minus_RMM_minus_initial':total-free-m['current']-initial,'gate_chunks':chunks})
 report['A'].append({'case':str(d.relative_to(P/'a/formal-evidence')),'queries_per_rep':count,'repeats':reps,'answer_payload_sha':hashlib.sha256(aa.tobytes()).hexdigest(),'start':start,'initial_used':initial,'gate_GBps':c.get('visible_gbps',0),'rows':checks,'source_sha':j['script_sha256'],'cache_rank_loaded_sha':c['store']['rank_sha256'],'gate_source_sha':c.get('rate_gate_sha256')})
# Freeze matches the measured tune selection, retaining failed rows separately.
D=P/'a/formal-evidence/endpoints-v2';t=json.loads((D/'tuning.json').read_text());f=json.loads((D/'frozen.json').read_text())
for pq in (128,256):
 good=[r for r in t if r['pq']==pq and r['returncode']==0 and all(s['recall_at10']>=.96 for s in r['summary']['results'])];best=max(good,key=lambda r:r['qps']);assert all(best[k]==f['chosen'][str(pq)][k] for k in ['inner','refine','qps'])
report['A_original_freeze_matches_tuning']=True
D=P/'review/b-archive/results'
for f in sorted(D.glob('*.rep0.ids')):
 stem=f.name.replace('.rep0.ids','');cf=D/(stem+'.command.json')
 if not cf.exists():continue
 c=json.loads(cf.read_text());start,count=map(int,c['cmd'][4:6]);times=list(csv.DictReader((D/(stem+'.timing.csv')).open()));repfiles=sorted(D.glob(stem+'.rep*.ids'));res=[]
 for ff in repfiles:
  rep=int(ff.name.split('.rep')[-1].split('.')[0]);ids=np.fromfile(ff,np.int32).reshape(count,10);r=recall(ids,start);res.append({'rep':rep,'recall':r,'file_sha256':sha(ff)})
 if stem.startswith('formal'):assert all(r['recall']>=.96 for r in res) and {r['rep'] for r in res}=={-1,0,1,2}
 report['B'].append({'case':stem,'start':start,'count':count,'answers':res,'contexts_sampled':sorted(set(int(r['context_bytes']) for r in times)),'sampled_total_used':sorted(set(int(r['device_bytes_after']) for r in times))})
# Explicit equivalence of terminal cap C1/C4 arrays, every timed repetition.
for rep in range(3):
 a=np.fromfile(D/f'formal_r64_cap64_c1.rep{rep}.ids',np.int32);b=np.fromfile(D/f'formal_r64_cap64_c4.rep{rep}.ids',np.int32);assert np.array_equal(a,b)
report['B_cap64_C1_C4_equal_all3rep']=True
report['A_cases']=len(report['A']);report['A_query_outputs']=sum(x['queries_per_rep']*x['repeats'] for x in report['A']);report['gate_chunks']=sum(r['gate_chunks'] for x in report['A'] for r in x['rows']);report['B_query_outputs']=sum(x['count']*len(x['answers']) for x in report['B']);(P/'review/a_b_gate_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ['A_cases','A_query_outputs','gate_chunks','B_query_outputs','A_original_freeze_matches_tuning','B_cap64_C1_C4_equal_all3rep']}))
