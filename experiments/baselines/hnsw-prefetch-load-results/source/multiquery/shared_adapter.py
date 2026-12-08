"""One shared resource budget and paired query arrivals; remote-only replay adapter."""
import socket,sys,json,time,hashlib
from pathlib import Path
from functools import lru_cache
from dataclasses import fields
import numpy as np
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
D=Path(__file__).resolve().parent;R=D.parent
sys.path.insert(0,str(R));sys.path.insert(0,str(R/'concurrent_analysis'))
import candidate_twophase_experiment as E
from shared_simulator import Config,run_stream
from shared_load_ledger import shared_ledger
from budget import cache_plan,pinned_mask
from arrivals import make_stream
from load_metrics import stream_metrics,closed_loop_metrics

@lru_cache(None)
def data(split):
    return E.load(split),E.load_scores(split,'pq8t')
@lru_cache(None)
def profile(path):
    return json.loads(Path(path).read_text())
def run_case(split,layout,spec,gpu_mode,rate,seed,limit=None,warmup_cycles=1,measure_cycles=4,
             max_active=32,global_spec_window=512,closed_loop=False,gpu_profile_path=None,
             policy_profile_path=None,config_overrides=None,bootstrap_reps=0,include_upper=True):
    started=time.perf_counter();queries,flat=data(split);queries=queries if limit is None else queries[:limit]
    s=dict(spec);s['combine_cached']=False
    vp,banks=E.maps(layout);account=shared_ledger(s['method'],s.get('pool_mib',16),max_active,global_spec_window)
    plan=cache_plan(account['incremental'],s.get('pin_fraction',0.))
    pins=pinned_mask(np.load(R/f'{layout}_train_hot_order.npy'),plan['pinned_pages'])
    pp=Path(policy_profile_path or R/'gpu_candidate_no_gate_profile.json')
    gp=Path(gpu_profile_path or D/'shared_gpu_final_profile.json')
    p=profile(str(pp));g=profile(str(gp))
    scores=[E.query_scores(flat,i) for i in range(len(queries))] if s['method']=='pq8t' else None
    upper_stages=0
    if include_upper:
        upper=json.loads((D/'upper_work_counts.json').read_text())['splits'][split]['rows'][:len(queries)]
        expanded=[]
        for i,(source,u) in enumerate(zip(queries,upper)):
            assert source['query_id']==u['query_id']
            assert source['parents'][1]==u['final_entry'] and source['demands'][0]==[] and source['compute_counts'][0]==1
            counts=list(u['distance_counts']);n=len(counts);q=dict(source)
            for key in ['demands','predictions','queue','queue_scores','frontier_nodes','frontier_predictions','_gated_exact']:
                if key in q:q[key]=[[] for _ in counts]+source[key]
            q['parents']=[-1 for _ in counts]+source['parents']
            q['compute_counts']=counts+[0]+source['compute_counts'][1:]
            if scores is not None:scores[i]=[(np.empty(0,np.float32),np.empty(0,np.float32)) for _ in counts]+scores[i]
            expanded.append(q);upper_stages+=n
        queries=expanded
    work=[dict(demands=[[v for v in w if not pins[vp[v]]] for w in q['demands']],compute_counts=q['compute_counts'],frontier_nodes=q['frontier_nodes'],query_id=q['query_id']) for q in queries]
    def factory(q,qi,rid):
        obj=E.CausalPolicy(queries[qi],vp,pins,s,p,None if scores is None else scores[qi]);obj.page_bank=banks
        return obj
    stream=make_stream([q['query_id'] for q in queries],rate,seed,warmup_cycles,measure_cycles,split=split)
    if closed_loop:
        for r in stream['records']:r['arrival_us']=0.
        stream['metadata']['closed_loop']=True
    cfg=dict(host_cache_pages=plan['lru_pages'],max_active=max_active,global_spec_window=global_spec_window,
             per_query_spec_window=s['budget'],exact_cost_by_count=g.get('persistent_exact_cost_by_count',p['common_exact']['warm_by_count_us']),
             gpu_mode=gpu_mode,gpu_max_batch=32 if gpu_mode=='dispatch_microbatch_max32' else 1)
    supported={x.name for x in fields(Config)}
    if 'measurement_start_us' in supported and not closed_loop:
        cfg.update(measurement_start_us=stream['metadata']['measurement_start_us'],measurement_end_us=stream['metadata']['measurement_end_us'])
    if config_overrides:cfg.update(config_overrides)
    result=run_stream(work,stream['records'],vp,banks,Config(**cfg),factory,g)
    metrics=closed_loop_metrics(result,stream['metadata']['warmup_requests']) if closed_loop else stream_metrics(result,stream['metadata'],bootstrap_reps=bootstrap_reps)
    if not closed_loop:
        metrics['measurement_completed_throughput_qps']=metrics['completed_qps']
        metrics['nonstationary']=metrics['stability_classification']=='overload_evidence'
    return dict(split=split,layout=layout,spec=s,gpu_mode=gpu_mode,ledger=account,cache_plan=plan,
        policy_profile_path=str(pp),policy_profile_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),
        gpu_profile_path=str(gp),gpu_profile_sha256=hashlib.sha256(gp.read_bytes()).hexdigest(),
        source_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in [Path(__file__),Path(E.__file__),R/'concurrent_analysis/shared_simulator.py',R/'shared_load_ledger.py']},
        stream_metadata=stream['metadata'],include_upper=include_upper,upper_distance_stages_in_query_catalog=upper_stages,metrics=metrics,result=result,wall_seconds=time.perf_counter()-started)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--layout',default='gorder');ap.add_argument('--family',choices=['ordinary','candidate'],default='ordinary')
    ap.add_argument('--gpu-mode',default='persistent_serial_lane1');ap.add_argument('--rate',type=float,default=5000);ap.add_argument('--limit',type=int,default=32)
    ap.add_argument('--seed',type=int,default=20261117);ap.add_argument('--measure-cycles',type=int,default=1);ap.add_argument('--closed-loop',action='store_true');ap.add_argument('--output',required=True)
    args=ap.parse_args();f=json.loads((R/'candidate_final_frozen.json').read_text())['selections'][args.layout][args.family]
    rec=run_case('validation',args.layout,f['spec'],args.gpu_mode,args.rate,args.seed,args.limit,1,args.measure_cycles,closed_loop=args.closed_loop)
    Path(args.output).write_text(json.dumps(rec));print(json.dumps({'metrics':rec['metrics'],'wall_seconds':rec['wall_seconds'],'global':rec['result']['global']},indent=2),flush=True)
