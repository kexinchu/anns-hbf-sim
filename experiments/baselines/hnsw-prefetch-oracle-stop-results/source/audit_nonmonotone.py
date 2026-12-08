"""Remote-only analytical counterexample using the unmodified shared event engine."""
import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,hashlib,sys
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;R=D.parent
sys.path.insert(0,str(R/'concurrent_analysis'))
from shared_simulator import Config,run_stream
gp=R/'multiquery/shared_gpu_final_profile.json';profile=json.loads(gp.read_text())
queries=[{'query_id':0,'demands':[[0]],'compute_counts':[1]},{'query_id':1,'demands':[[]],'compute_counts':[1]}]
requests=[{'query_index':0,'request_id':0,'arrival_us':0.},{'query_index':1,'request_id':1,'arrival_us':1.}]
cfg=Config(banks=1,channels=1,slots=2,credits=2,sense_us=.5,page_bytes=1000,channel_bytes_per_us=2000.,host_cache_pages=8,max_active=2,global_spec_window=2,per_query_spec_window=2,gpu_mode='dispatch_microbatch_max32',gpu_max_batch=32,record_operations=True,record_gpu_batches=True)
original=run_stream(queries,requests,np.array([0]),np.array([0]),cfg,gpu_profile=profile)
zero_queries=[dict(q,demands=[[]]) for q in queries]
zero=run_stream(zero_queries,requests,np.array([0]),np.array([0]),cfg,gpu_profile=profile)
a=original['requests'];b=zero['requests']
assert len(original['gpu_batches'])==1 and original['gpu_batches'][0]['request_ids']==[0,1]
assert len(zero['gpu_batches'])==2
assert b[1]['response_us']>a[1]['response_us']
assert np.quantile([x['response_us'] for x in b],.99)>np.quantile([x['response_us'] for x in a],.99)
out=dict(host=socket.gethostname(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),engine_sha256=hashlib.sha256((R/'concurrent_analysis/shared_simulator.py').read_bytes()).hexdigest(),profile_sha256=hashlib.sha256(gp.read_bytes()).hexdigest(),purpose='counterexample to treating a work-conserving fixed-scheduler zero-I/O replay as an optimal latency bound',real_profile_exact_batch_us=profile['services']['exact']['duration_us_by_batch'],toy_HBF='one page q0, sense .5us plus transfer .5us; q1 arrives at1us and needs no HBF; no CPU timing or local execution',original=original,zero_io=zero,verdict='PASS: removing all HBF I/O worsens q1 response and empirical p99 through batch splitting; optimal relaxed oracle may instead idle, so greedy replay is a witness not an optimum',q1_response_original_us=a[1]['response_us'],q1_response_zero_io_us=b[1]['response_us'])
(D/'audit_nonmonotone.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:out[k] for k in ['host','verdict','q1_response_original_us','q1_response_zero_io_us']},indent=2))
