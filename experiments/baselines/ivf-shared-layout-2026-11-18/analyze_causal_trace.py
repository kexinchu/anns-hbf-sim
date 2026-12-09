"""Remote ordinal diagnostic; no inference of device commit times or speedups."""
import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--base',type=Path,required=True)
a=p.parse_args()
dtype=np.dtype([(k,'<u8') for k in ('kind','batch','page','id')]+[(k,'<f4') for k in ('lower','estimate','tau','pad')])
assert dtype.itemsize==48
shape=np.fromfile(a.base,dtype='<u4',count=2)
base=np.memmap(a.base,mode='r',dtype='<f4',offset=8,shape=tuple(shape))
qp=a.root/'rabitq_inputs/validation.fbin'
qs=np.fromfile(qp,dtype='<u4',count=2)
queries=np.memmap(qp,mode='r',dtype='<f4',offset=8,shape=tuple(qs))
rows=[]
for qid in range(16):
    z=np.fromfile(a.root/f'causal_trace/qd16.{qid}.bin',dtype=dtype)
    assert (np.diff(z['batch'].astype(np.int64))>=0).all()
    cand=z[z['kind']==1]
    assert len(np.unique(cand['id']))==len(cand)
    assert cand['id'].max()<len(base)
    stages={int(z[j]['page']):int(j) for j in np.flatnonzero(z['kind']==2)}
    completes={int(z[j]['page']):int(j) for j in np.flatnonzero(z['kind']==3)}
    ready={int(z[j]['page']):int(j) for j in np.flatnonzero(z['kind']==6)}
    assert len(stages)==np.count_nonzero(z['kind']==2)
    assert len(completes)==np.count_nonzero(z['kind']==3)
    assert stages.keys()==completes.keys() and stages.keys()<=ready.keys()
    assert all(ready[pg]<stages[pg]<completes[pg] for pg in stages)
    updates=np.flatnonzero(z['kind']==5)
    taus=z['tau'][updates]
    assert (np.diff(taus.astype(np.float64))<=0).all()
    final_tau=float(taus[-1])
    # Exact distances of ALL scanned records, including memory-pruned records.
    order=np.argsort(cand['id'])
    x=np.asarray(base[cand['id'][order]],dtype=np.float64)
    dist=np.empty(len(cand),dtype=np.float64)
    dist[order]=np.square(x-np.asarray(queries[qid],dtype=np.float64)).sum(axis=1)
    del x
    exact_threshold=float(np.partition(dist,9)[9])
    pages,inv=np.unique(cand['page'],return_inverse=True)
    minima=np.full(len(pages),np.inf)
    np.minimum.at(minima,inv,dist)
    min_lookup=dict(zip(map(int,pages),map(float,minima)))
    categories={k:0 for k in ('needed_or_tied','ready_before_stage','staged_before_observed_completion','after_observed_completion','bound_never_excludes')}
    exact_excludes=0
    exact_still_loose=0
    native_loose_but_exact_excludes=0
    early=0
    for pg,s in stages.items():
        if min_lookup[pg]<=exact_threshold:
            categories['needed_or_tied']+=1
            continue
        bound=float(z[s]['lower'])
        if bound>exact_threshold:
            exact_excludes+=1
        else:
            exact_still_loose+=1
        crossed=updates[taus<bound]
        if len(crossed)==0:
            categories['bound_never_excludes']+=1
            native_loose_but_exact_excludes+=int(bound>exact_threshold)
        elif crossed[0]<s:
            categories['ready_before_stage']+=1
            early+=1
        elif crossed[0]<completes[pg]:
            categories['staged_before_observed_completion']+=1
        else:
            categories['after_observed_completion']+=1
    assert sum(categories.values())==len(stages)
    # Pending pages never issued are the existing policy's avoidance, not new gain.
    row=dict(query_row=qid,records=len(cand),ready_pages=len(ready),staged_pages=len(stages),
             already_avoided_ready_pages=len(ready.keys()-stages.keys()),
             native_final_tau=final_tau,exact_scanned_top10_threshold=exact_threshold,
             irrelevant_pages_excluded_by_exact_oracle_tau=exact_excludes,
             irrelevant_pages_not_excluded_even_by_exact_oracle_tau=exact_still_loose,
             native_never_excludes_but_exact_oracle_tau_does=native_loose_but_exact_excludes,
             stages_with_bound_above_current_tau=int(sum(z[s]['lower']>z[s]['tau'] for s in stages.values())),
             categories=categories)
    assert row['stages_with_bound_above_current_tau']==0 and early==0
    rows.append(row)
summary={k:float(np.mean([r['categories'][k] for r in rows])) for k in rows[0]['categories']}
out=dict(host=socket.gethostname(),queries=16,rows=rows,mean_categories=summary,
         mean_staged_pages=float(np.mean([r['staged_pages'] for r in rows])),
         mean_already_avoided_ready_pages=float(np.mean([r['already_avoided_ready_pages'] for r in rows])),
         exact_threshold_control={k:float(np.mean([r[k] for r in rows])) for k in
             ('irrelevant_pages_excluded_by_exact_oracle_tau','irrelevant_pages_not_excluded_even_by_exact_oracle_tau','native_never_excludes_but_exact_oracle_tau_does')},
         scope='Instrumented native ordinal history; staged request is not hardware sense commitment. Exact top10 is restricted to actually probed records, not the entire corpus. Needed-or-tied is conservative. No timing or legal-counterfactual claim.')
(a.root/'causal_trace/analysis.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))
