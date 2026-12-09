"""Read-only recomputation. Execute on cloudsys01 against immutable artifacts."""
from pathlib import Path
import json,gzip,csv,hashlib,collections
import numpy as np
R=Path('/home/kec23008/hbf-pq-prefetch-remote/hnsw-cheap-prefetch')
trace_path=R/'confirmation527_causal.json.gz'
trace=json.load(gzip.open(trace_path,'rt'))
D=R.parent/'hnsw-layout-diagnosis'; S=R.parent/'hnsw-layout-generalization'
result={'execution_host':'cloudsys01.engr.uconn.edu','scope':'raw causal CPU-HNSW trace statistics and frozen-model artifact recomputation; no new GPU or HBF measurement','trace':{'path':str(trace_path),'sha256':hashlib.sha256(trace_path.read_bytes()).hexdigest(),'queries':len(trace),'keys':list(trace[0])},'layouts':{}}
for name,pages,banks in [('gorder',np.load(D/'objective_long_0.npy'),np.load(D/'objective_long_0_banks.npy')),('porder',np.load(S/'layouts/porder4096_strict.npy')//8,np.load(S/'layouts/porder4096_strict_banks.npy'))]:
 agg=collections.Counter(); per=[]; hist=np.zeros(256,dtype=np.int64)
 for q in trace:
  z=collections.Counter(); ever=set(); vecs=set()
  for w in q['demands']:
   v=list(set(w)); p=set(map(int,pages[v])); new=p-ever; ever|=p;vecs.update(v)
   counts=np.bincount(banks[list(p)].astype(int),minlength=256) if p else np.zeros(256,dtype=int)
   hist+=counts
   coldcounts=np.bincount(banks[list(new)].astype(int),minlength=256) if new else np.zeros(256,dtype=int)
   z.update({'waves':1,'nonempty_waves':bool(v),'vectors':len(v),'wave_pages':len(p),'cold_pages':len(new),'nonempty_cold_waves':bool(new),'active_banks':np.count_nonzero(counts),'max_bank_sum':int(max(counts)),'cold_max_bank_sum':int(max(coldcounts)),'independent_bank_min_rounds':int(bool(new))})
  z['unique_vectors']=len(vecs);z['unique_pages']=len(ever);per.append(dict(z));agg.update(z)
 sums=dict(agg);sums={k:float(v) for k,v in sums.items()}
 result['layouts'][name]={'means':{k:v/len(trace) for k,v in sums.items()},'wave_vector_bytes_over_fullpage_outputs':sums['vectors']*512/(sums['wave_pages']*4096),'whole_query_unique_vector_bytes_over_compulsory_page_bytes':sums['unique_vectors']*512/(sums['unique_pages']*4096),'aggregate_demand_bank_max_over_mean':float(hist.max()/hist.mean()),'demand_bank_counts':hist.tolist(),'scope':'no host cache, no physical sensing replay, no prefetch. Active-bank counts and cold-rounds are descriptive, not latency attribution.'}
load_rows=list(csv.DictReader(open(R/'multiquery/load_report/per_seed.csv')))
load_agg=json.load(open(R/'multiquery/load_report/aggregate.json'))
keys=['completed_qps','p99_response_us','gpu_util','bank_sense_util','link_util','mean_gpu_service_us','mean_gpu_queue_wait_us','mean_hbf_demand_wait_us','senses_per_request','unused_spec_per_request','gpu_exact_mean_batch']
result['load_recomputed']=[]
for layout in ['gorder','porder']:
 for rate in [16000,24000]:
  for method in ['ordinary','pq8t']:
   rows=[r for r in load_rows if r['layout']==layout and r['gpu_mode']=='dispatch_microbatch_max32' and r['closed']=='False' and float(r['rate'])==rate and r['method']==method]
   assert len(rows)==2
   data={k:float(np.mean([float(r[k]) for r in rows])) for k in keys}
   published=next(r for r in load_agg if r['layout']==layout and r['gpu_mode']=='dispatch_microbatch_max32' and not r['closed'] and r['rate']==rate and r['method']==method)
   assert all(abs(data[k]-published[k])<1e-8 for k in keys)
   result['load_recomputed'].append(dict(layout=layout,rate=rate,method=method,**data))
ora=json.load(open(R/'oracle_stop/report/aggregate.json'))
result['oracle_closed']=[]
for layout in ['gorder','porder']:
 base=next(x for x in ora if x['layout']==layout and x['label']=='ordinary' and x['closed'])['completed_qps']
 for label in ['ordinary','actual_pq','instant_retuned_code','proposal_oracle_code','h2_code_selected_start','future_best','no_hbf']:
  x=next(x for x in ora if x['layout']==layout and x['label']==label and x['closed'])
  result['oracle_closed'].append({'layout':layout,'label':label,'qps':x['completed_qps'],'relative_to_ordinary':x['completed_qps']/base-1,'gpu_busy_fraction':x.get('gpu_busy_fraction'),'bank_busy_fraction':x.get('bank_busy_fraction'),'mean_exact_batch':x.get('exact_mean_batch')})
profile=json.load(open(R/'multiquery/shared_gpu_final_profile.json'))
curve=profile['services']['exact']['duration_us_by_batch']
bounds=json.load(open(R/'oracle_stop/report/strict_bounds.json'))
min_per=min(float(v)/int(k) for k,v in curve.items())
result['bound_arithmetic']={'min_gpu_us_per_task':min_per,'reported_min_matches':abs(min_per-bounds['min_gpu_time_per_task_us'])<1e-12,'recomputed_asymptotic_qps':1e6/(bounds['mean_exact_tasks']*min_per),'reported_asymptotic_qps':bounds['asymptotic_batch_QPS_upper_bound'],'scope':bounds['scope']}
frozen=json.load(open(R/'multiquery/load_report/frozen_selection_refined.json'))
result['ordinary_frozen']=[{'cell':c['cell'],'spec':c['ordinary']['spec'],'validation_p99_us':c['ordinary']['mean_seed_p99_response_us']} for c in frozen['selection'] if c['cell']['gpu_mode']=='dispatch_microbatch_max32']
result['trace_metadata']=json.load(open(R/'confirmation527_trace_metadata.json'))
assert result['trace']['sha256']==result['trace_metadata']['artifacts']['confirmation527_causal.json.gz']
for entry in result['layouts'].values():
 m=entry['means']; entry['active_banks_per_nonempty_wave']=m['active_banks']/m['nonempty_waves']; entry['vectors_per_nonempty_wave']=m['vectors']/m['nonempty_waves']
result['model_capacity_arithmetic']={'sense_page_supply_GBs':256*4096/2.72/1000,'output_GBs':16*24,'note':'Near equality is a parameter choice, not independent hardware evidence'}
result['verification']='PASS: per-seed means equal all checked published aggregates; bound arithmetic recomputed; trace and mappings read independently.'
print(json.dumps(result,indent=2))
