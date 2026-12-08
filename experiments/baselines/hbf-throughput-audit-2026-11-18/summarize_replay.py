"""Run on the same remote CPU host after all sensitivity cases finish."""
import json, hashlib, socket
from pathlib import Path
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent
rows=json.loads((R/'replay_summary.json').read_text())
protocol=json.loads((R/'protocol.json').read_text())
expected={(n,s) for n in protocol['names'] for s in protocol['seeds']}
assert len(rows)==len(expected) and {(x['name'],x['seed']) for x in rows}==expected
for x in rows:
    assert hashlib.sha256(Path(x['path']).read_bytes()).hexdigest()==x['sha256']
for p,h in protocol['source_hashes'].items():
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
def mean(xs):return sum(xs)/len(xs)
def batch(x):
    h=x['gpu_batch_histogram'];a=[(int(k.split(':')[1]),v) for k,v in h.items() if k.startswith('exact:')]
    return sum(n*c for n,c in a)/sum(c for n,c in a)
out=[]
for name in protocol['names']:
    rr=sorted([x for x in rows if x['name']==name],key=lambda x:x['seed'])
    assert all(x['metrics']['query_count']==1054 for x in rr)
    if name=='strict':
        assert all(x['extra']['same_bank_sense_during_any_transfer']==0 and
                   x['extra']['same_bank_sense_before_previous_transfer_done']==0 for x in rr)
    out.append(dict(name=name,seeds=[x['seed'] for x in rr],
        mean_completed_qps=mean([x['metrics']['completed_qps'] for x in rr]),
        mean_seed_p99_us=mean([x['metrics']['p99_response_us'] for x in rr]),
        p99_by_seed_us=[x['metrics']['p99_response_us'] for x in rr],
        mean_bank_busy=mean([x['extra']['mean_bank_busy_fraction'] for x in rr]),
        mean_seed_max_bank_busy=mean([x['extra']['max_bank_busy_fraction'] for x in rr]),
        mean_exact_batch_all_run=mean([batch(x) for x in rr]),
        stability=[x['metrics']['stability_classification'] for x in rr],
        backlog_growth=[x['metrics']['backlog_growth'] for x in rr],
        config=rr[0]['config'],ledger=rr[0]['ledger'],
        cold_sense_overlap_counts=[x['extra']['same_bank_sense_before_previous_transfer_done'] for x in rr],
        transfer_overlap_counts=[x['extra']['same_bank_sense_during_any_transfer'] for x in rr]))
result=dict(complete=True,rows=len(rows),queries_per_seed=1054,
    source_integrity_pass=True,strict_invariants_pass=True,aggregates=out,
    scope='two-seed fixed-policy finite-window sensitivity at 24k offered QPS; p99 is mean of seed quantiles; no CI/capacity claim',
    resource_counterfactuals=['sense_quarter','sense4','link4','gpu_half','slots8','cache32m'],
    count_scope='exact batch and overlap counts include warmup and drain; busy uses measurement window')
(R/'sensitivity_aggregate.json').write_text(json.dumps(result,indent=2))
for x in out:
    print(x['name'],round(x['mean_completed_qps'],1),round(x['mean_seed_p99_us'],2),
          round(x['mean_bank_busy']*100,2),round(x['mean_seed_max_bank_busy']*100,2),
          round(x['mean_exact_batch_all_run'],2),x['stability'])
print('COMPLETE',len(rows),'source_integrity_pass strict_invariants_pass')
