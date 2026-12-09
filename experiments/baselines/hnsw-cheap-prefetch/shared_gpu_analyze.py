from pathlib import Path
import json,csv,socket,hashlib
import numpy as np
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;D=R/'multiquery';out={'scope':'Actual remoteGPU1 RTX A6000 GDDR6 primitive service measurements; full batch duration shared by all tasks, not divided latency; no HBF E2E.','max_active_queries':32,'per_query_PQ_LUT_bytes':8192,'fixture':'256-query global LUT allocation2MiB and preloadedarrivalraw are benchmarkfixtures, not free deploymentmemory; full1M PQ8 codes resident. max32score uses deterministic random IDs across1M real codes; exactmax32 reads32 actualarrival slots including zero padding, always computes32 distances.','services':{},'diagnostics':{},'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [R/'shared_gpu_benchmark.cu',R/'shared_gpu_max32_benchmark.cu']}}
for file,fixture in [('shared_gpu_times.csv','actual_frontiers'),('shared_gpu_max32_times.csv','max32')]:
 rows=list(csv.DictReader(open(D/file)));groups={}
 for z in rows:groups.setdefault((z['mode'],z['cache'],z['kind'],int(z['batch'])),[]).append(z)
 table={}
 for (mode,cache,kind,b),zs in groups.items():
  ev=np.array([float(z['event_us']) for z in zs]);host=np.array([float(z['host_wall_us']) for z in zs]);v=np.array([int(z['vectors']) for z in zs]);item={'event_mean_us':float(ev.mean()),'event_p50_us':float(np.median(ev)),'event_p95_us':float(np.quantile(ev,.95)),'host_mean_us':float(host.mean()),'vectors_per_task_mean':float(v.mean()/b),'rounds':len(zs)}
  table.setdefault(mode,{}).setdefault(cache,{}).setdefault(kind,{})[str(b)]=item
 out['diagnostics'][fixture]=table
# Conservative primary microbatch service curve: max32 work, warm median service.
# Raw distributions retained. P95 and cold are explicit sensitivities, not mixed into latency/QPS.
for kind in ['prep','score','exact']:
 values=out['diagnostics']['max32']['microbatch']['warm'][kind];out['services'][kind]={'count_domain':'32 candidates/vectors per task (prep=PQ8 full2048entry LUT)','batch_size':values,'duration_us_by_batch':{b:v['event_mean_us'] for b,v in values.items()},'p95_us_by_batch':{b:v['event_p95_us'] for b,v in values.items()}}
out['scheduler_contract']='One shared nonpreemptiveGPU; when idle choose oldest ready task kind, collect up toB currentlyready tasks of that kind with no deliberate batching delay, complete all after full measured batch duration; queuedtasks wait; others IO progress. For unmeasured batch sizes conservatively round up to next measured size. GPUwork may not overlap anotherGPUbatch in this primary model. Record formation size and wait separately. Maxactive32 globally.'
(D/'shared_gpu_service_profile.json').write_text(json.dumps(out,indent=2));print({k:v['duration_us_by_batch'] for k,v in out['services'].items()});print('SHA256',hashlib.sha256((D/'shared_gpu_service_profile.json').read_bytes()).hexdigest())
