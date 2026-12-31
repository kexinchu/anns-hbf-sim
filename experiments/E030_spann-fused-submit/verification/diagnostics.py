"""Read-only verification of E030 additional rerank and zero-kernel-fee diagnostics."""
import json
from pathlib import Path

import numpy as np

from verify_replay import ROOT,dispatch,limits,read

EXP=Path(__file__).resolve().parents[1]
scores=json.loads((EXP/'results/scores-001/raw/scores.json').read_text())
assert len(scores)==12
with np.load(ROOT/'experiments/E023_page-prune/verification/oracle.npz') as ref:
    keys=ref['final']
with np.load(ROOT/'build/tier30/spann/staged/p35.npz') as s:
    active=s['active']
    ranks=s['selected_heads']
with np.load(ROOT/'build/tier30/spann/directory.npz') as d:
    counts=d['counts']
rows=0
for batch,lane in ((0,0),(0,36),(31,9),(31,63)):
    group=[r for r in scores if (r['batch'],r['lane'])==(batch,lane)]
    assert {r['mode'] for r in group}=={'old_span','fused_span','indexed_span'}
    i=batch*64+lane
    n=int(counts[ranks[i][active[i]]].sum())
    assert {r['candidates'] for r in group}=={n}
    assert len({r['distance_sha256'] for r in group})==1
    for r in group:
        np.testing.assert_array_equal(np.array(r['top_keys'],dtype='u8'),keys[i])
    rows+=n
raw=EXP/'results/free-builder-001/raw'
cap=limits()
with np.load(raw/'timeline.npz') as trace:
    for attr in ('','_meta','_stat','_meter','_work'):
        np.testing.assert_array_equal(trace['half_projected_span'+attr],trace['projected_span'+attr])
    delta=(trace['projected_span_meta'][:,4]-trace['baseline_span_meta'][:,4])*1000
    np.testing.assert_allclose(delta,-cap)
    batch_times=[]
    elapsed=0.
    for rep in range(2):
        q=slice(16*rep,16*rep+16)
        t=slice(32*rep,32*rep+32)
        lat,ms,_=dispatch(rep,2048,4096,2,trace['projected_span'][t],trace['projected_span_meta'][q,4])
        elapsed+=ms
        batch_times.extend(lat)
    metrics=next(x for x in read(raw/'passes.csv') if x['rep']=='both' and x['scenario']=='projected')
    assert abs(float(metrics['qps'])-2048000/elapsed)<1e-6
    assert abs(float(metrics['mean_ms'])-np.mean(batch_times))<1e-9
print(json.dumps(dict(distinct_queries=4, compared_scores_per_arm=rows, direct_and_indexed_rank_keys='exact',
                      free_builder_mean_gate_credit_us=cap.mean(), free_builder_qps=2048000/elapsed),indent=2))
