"""Paired open-loop arrivals and nonreplacement query cycles.

Pure stream construction, no search, cost replay, or rate/config selection.
"""
from pathlib import Path
import hashlib,json,math
import numpy as np

def make_stream(query_ids,rate_qps,seed,warmup_cycles=1,measure_cycles=4,arrival_kind='poisson',split='validation'):
    ids=np.asarray(query_ids,dtype=np.int64)
    assert ids.ndim==1 and len(ids)>0 and len(set(ids.tolist()))==len(ids)
    assert rate_qps>0 and math.isfinite(rate_qps)
    assert warmup_cycles>=0 and measure_cycles>=1
    assert arrival_kind in ('poisson','constant')
    children=np.random.SeedSequence(int(seed)).spawn(2)
    order_rng=np.random.default_rng(children[0]);arrival_rng=np.random.default_rng(children[1])
    cycles=int(warmup_cycles+measure_cycles);order=np.concatenate([order_rng.permutation(len(ids)) for _ in range(cycles)])
    n=len(order);unit_gaps=arrival_rng.exponential(1.,n) if arrival_kind=='poisson' else np.ones(n)
    gaps=unit_gaps*(1_000_000./rate_qps)
    arrivals=np.r_[0.,np.cumsum(gaps[:-1])];end=float(gaps.sum());warm_count=warmup_cycles*len(ids);start=float(arrivals[warm_count])
    records=[{'request_id':int(i),'query_index':int(q),'query_id':int(ids[q]),'arrival_us':float(arrivals[i]),'phase':'warmup' if i<warm_count else 'measure','cycle':int(i//len(ids)),'position_in_cycle':int(i%len(ids))} for i,q in enumerate(order)]
    h=lambda a,d:hashlib.sha256(np.asarray(a,dtype=d).tobytes()).hexdigest()
    metadata={'split':split,'seed':int(seed),'arrival_kind':arrival_kind,'rate_qps_nominal':float(rate_qps),'query_count':len(ids),'warmup_cycles':int(warmup_cycles),'measure_cycles':int(measure_cycles),'warmup_requests':int(warm_count),'measure_requests':int(measure_cycles*len(ids)),'total_requests':int(n),'measurement_start_us':start,'measurement_end_us':end,'measurement_duration_us':end-start,'measured_offered_qps':measure_cycles*len(ids)*1e6/(end-start),'query_ids_sha256':h(ids,'<i8'),'query_index_order_sha256':h(order,'<i8'),'arrival_us_sha256':h(arrivals,'<f8'),'unit_interarrival_sha256':h(unit_gaps,'<f8'),'rng':'NumPy default_rng PCG64, SeedSequence(seed).spawn(2), child0 order child1 arrivals','order_rule':'Independent full random permutation per cycle; no replacement within a cycle. Same query order and normalized arrival gaps across rates for a fixed seed.','window_rule':'Fixed scheduled interval from first measured arrival to virtual next arrival after final measured request; response includes external admission wait; drain reported separately.','tail_statistics':'Do not use IID query bootstrap for shared-state tail latency. Report seed range or time-block bootstrap and nonstationarity diagnostics.','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return {'records':records,'metadata':metadata}

if __name__=='__main__':
    import argparse,socket
    assert socket.gethostname().startswith(('cloudsys','kexin-server'))
    p=argparse.ArgumentParser();p.add_argument('--split',default='validation');p.add_argument('--rate',type=float,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--warmup-cycles',type=int,default=1);p.add_argument('--measure-cycles',type=int,default=4);p.add_argument('--arrival-kind',default='poisson');p.add_argument('--freeze');p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(__file__).resolve().parent.parent
    if a.split!='validation':assert a.freeze and Path(a.freeze).is_file(),'nonvalidation streams require a preexisting frozen workload/configuration record'
    out=make_stream(np.load(root/f'{a.split}_query_ids.npy'),a.rate,a.seed,a.warmup_cycles,a.measure_cycles,a.arrival_kind,a.split)
    if a.freeze:out['metadata']['freeze_sha256']=hashlib.sha256(Path(a.freeze).read_bytes()).hexdigest()
    Path(a.output).write_text(json.dumps(out,indent=2));print(json.dumps(out['metadata'],indent=2))
