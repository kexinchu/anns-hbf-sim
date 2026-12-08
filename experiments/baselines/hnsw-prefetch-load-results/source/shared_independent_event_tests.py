from pathlib import Path
import socket,sys,json,hashlib
import numpy as np
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;D=R/'concurrent_analysis';sys.path.insert(0,str(D));from shared_simulator import Config,run_stream,NullPolicy
out={};vp=np.arange(32);pb=np.zeros(32,dtype=int)
def requests(queries,times):return [{'request_id':i,'query_index':i,'query_id':i,'arrival_us':t} for i,t in enumerate(times)]
def cfg(**kw):return Config(**dict(dict(banks=1,channels=1,slots=2,credits=4,sense_us=10,page_bytes=1000,channel_bytes_per_us=1000,host_cache_pages=8,max_active=32,record_operations=True,record_gpu_batches=True),**kw))
def run(name,qs,ts,c=None,factory=None,gp=None,bankmap=pb):
 r=run_stream(qs,requests(qs,ts),vp,bankmap,c or cfg(),factory,gp);out[name]=r;return r
q=[{'demands':[[0]]},{'demands':[[0]]}];r=run('same_page_merge',q,[0,0]);assert r['global']['senses']==1 and r['global']['page_outputs']==1 and [x['completion_us'] for x in r['requests']]==[11,11] and r['global']['cross_query_inflight_merges']==1
r=run('shared_host_reuse',q,[0,20]);assert r['global']['senses']==1 and r['requests'][1]['completion_us']==20 and r['global']['shared_host_hits']==1
r=run('shared_LRU_eviction',[{'demands':[[0]]},{'demands':[[1]]},{'demands':[[0]]}],[0,20,40],cfg(slots=1,host_cache_pages=1));assert r['global']['senses']==3 and r['global']['host_evictions']==2
class Prefetch:
 def prepare(self,*args):return [0],0.
factory=lambda q,qi,rid:Prefetch() if rid==0 else NullPolicy()
r=run('foreign_wrong_prefetch_blocks',[{'demands':[[]],'compute_counts':[0]},{'demands':[[1]]}],[0,1],factory=factory);assert r['requests'][1]['completion_us']==21 and r['global']['globally_unused_prefetch']==1 and r['requests'][0]['completion_us']==0
r=run('foreign_prefetch_used_by_other',[{'demands':[[]],'compute_counts':[0]},{'demands':[[0]]}],[0,1],factory=factory);assert r['global']['globally_unused_prefetch']==0 and r['global']['owner_unused_but_other_used_prefetch']==1 and r['requests'][1]['completion_us']==11
bankmap=np.arange(32)%2;r=run('older_highbank_demand_fairness',[{'demands':[[0]]},{'demands':[[1]]},{'demands':[[2]]}],[0,1,2],cfg(banks=2,credits=1),bankmap=bankmap);assert [q['completion_us'] for q in r['requests']]==[11,22,33]
gp={'services':{k:{'duration_us_by_batch':{'1':10.,'2':12.,'4':15.,'8':20.,'16':25.,'32':30.}} for k in ['prep','score','exact']}}
qs=[{'demands':[[]],'compute_counts':[1]} for _ in range(2)]
r=run('gpu_batch_completes_together',qs,[0,0],cfg(gpu_mode='dispatch_microbatch_max32',gpu_max_batch=2),gp=gp);assert [q['completion_us'] for q in r['requests']]==[12,12] and r['global']['gpu_busy_us']==12 and r['gpu_batch_histogram']=={'exact:2':1}
r=run('gpu_serial_shared_lane',qs,[0,0],cfg(exact_per_vector_us=10));assert [q['completion_us'] for q in r['requests']]==[10,20] and r['global']['gpu_busy_us']==20
r=run('active_cap_and_admission_wait',[{'demands':[[]],'compute_counts':[1]} for _ in range(3)],[0,0,0],cfg(max_active=1,exact_per_vector_us=10));assert [q['admission_wait_us'] for q in r['requests']]==[0,10,20] and r['global']['max_active']==1
class Score:
 def prepare(self,*args):return [],10.
r=run('oldest_kind_priority',[{'demands':[[]],'compute_counts':[0]},{'demands':[[]],'compute_counts':[1]},{'demands':[[]],'compute_counts':[0]}],[0,0,0],cfg(gpu_mode='dispatch_microbatch_max32',gpu_max_batch=2),factory=lambda q,qi,rid:Score() if rid in [0,2] else NullPolicy(),gp=gp);assert [b['kind'] for b in r['gpu_batches']]==['score','exact'] and r['gpu_batches'][0]['request_ids']==[0,2] and r['requests'][1]['completion_us']==22
class Cost:
 def __init__(self):self.prep_charged_us=0.;self.approx_scored_vectors=0
 def prepare(self,*args):self.prep_charged_us+=4;self.approx_scored_vectors+=1;return [],10.
r=run('prep_score_and_IO_overlap',[{'demands':[[0]],'frontier_nodes':[[0]],'compute_counts':[1]}],[0],cfg(exact_per_vector_us=2),factory=lambda *a:Cost());assert [b['kind'] for b in r['gpu_batches']]==['prep','score','exact'] and r['requests'][0]['completion_us']==13
r=run('equal_time_demand_before_prefetch',[{'demands':[[]],'compute_counts':[0]},{'demands':[[1]]}],[0,0],factory=factory);assert r['requests'][1]['completion_us']==11,('same timestamp must collect demands before speculative admission',r['requests'][1]['completion_us'])
(D/'independent_event_audit.json').write_text(json.dumps({'source_sha256':hashlib.sha256((D/'shared_simulator.py').read_bytes()).hexdigest(),'passed':len(out),'cases':out},indent=2));print('PASSED',len(out),list(out))
