"""Re-read both engines' completions and compute per-condition signed discrepancies."""
import csv
import gzip
import json
from statistics import mean, median, quantiles

from offers import HERE, digest, frozen, samples
from pilot import E, ROOT, check, sha, wire

RUN = {'flashlab':'pilot-flashlab-002','detailed':'pilot-detailed-001'}
LINES = {'GBps':10,'p50_ns':10,'p95_ns':15,'p99_ns':20}


def metrics(tag, rows, engine):
    base = E/'results'/RUN[engine]
    info = json.loads((base/'run.json').read_text())
    assert info['status']=='completed'
    for suffix in ['input','jsonl']:
        fn = base/'raw'/(tag+'.'+suffix+'.gz')
        assert sha(fn)==info['raw_sha256'][str(fn.relative_to(ROOT))]
        data = gzip.decompress(fn.read_bytes())
        if suffix=='input':
            assert data==wire(rows,engine)
    ends = check(data,engine,rows)
    latencies = [ends[i+1] - x[2] for i,x in enumerate(rows)]
    span = max(ends.values()) - min(x[2] for x in rows)
    q = quantiles(latencies,n=100,method='inclusive')
    m = dict(GBps=len(rows)*4096/span,p50_ns=q[49],p95_ns=q[94],p99_ns=q[98],
             mean_ns=mean(latencies),first_ns=latencies[0],span_ns=span)
    if engine=='flashlab':
        replies = [json.loads(line) for line in data.splitlines()]
        stages = replies[1]['device_delta']['hbf']['stage_work']
        assert replies[-1]['result']=='stopped' and replies[-1]['end_of_session_drain']['tail_ns']==0
        n = len(rows)
        assert stages['array_read_work_ns']==2000*n and stages['ecc_latency_work_ns']==250*n
        # No queueing cost is attributed to another model's transport.
        m.update(ingress_ns=stages.get('ingress_queue_wait_work_ns',0)/n,
                 scheduler_ns=stages.get('scheduler_queue_wait_work_ns',0)/n,
                 ecc_wait_ns=stages.get('ecc_queue_wait_work_ns',0)/n)
    else:
        config = json.loads(data.splitlines()[0])
        summary = json.loads(data.splitlines()[-1])
        assert config['capacity_bytes']==512*2**30
        assert summary['core_busy_ps']==32000*len(rows) and summary['cache_hits']==0
        m.update(core_wait_ns=summary['core_wait_ps']/len(rows)/1000)
    return m


def main():
    assert frozen()==json.loads((HERE/'frozen.json').read_text())
    rows_out = []
    for tag, rows in samples():
        # Confirm equivalence from both packed addresses, separately from generation.
        for a,b,t in rows:
            q, ch = divmod(a,16)
            row, bank = divmod(q,16)
            group, offset = divmod(b,4096*256*2048)
            assert divmod(group,16)==(ch,bank) and offset==row*4096
        row = dict(case=tag,pattern=tag.split('-')[0])
        for engine in RUN:
            row.update({engine+'_'+k:v for k,v in metrics(tag,rows,engine).items()})
        for k in LINES:
            row[k+'_pct'] = 100*(row['detailed_'+k]/row['flashlab_'+k]-1)
        rows_out.append(row)
    path = HERE/'paired.csv'
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows_out[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows_out)
    summary = {}
    for pattern in ('balanced','burst','hotspot'):
        cond=[r for r in rows_out if r['pattern']==pattern]
        assert len(cond)==5
        summary[pattern]=dict(
            median={k:median(x[k] for x in cond) for k in rows_out[0] if k not in ('case','pattern')},
            over_line={k:sum(abs(x[k+'_pct'])>lim for x in cond) for k,lim in LINES.items()},
            max_abs_pct={k:max(abs(x[k+'_pct']) for x in cond) for k in LINES})
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
