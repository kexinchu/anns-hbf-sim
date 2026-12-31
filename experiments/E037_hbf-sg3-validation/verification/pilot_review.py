"""Reconstruct both input formats, completion boundaries and signed metrics independently."""
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median
from events import inspect

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[1]
C=BASE/'coordinator'


def digest(b):return hashlib.sha256(b).hexdigest()


def raw(run,case,suffix):
    info=json.loads((run/'run.json').read_text())
    assert info['status']=='completed' and info['exit_code']==0
    f=run/'raw'/f'{case}.{suffix}.gz'
    p=f.read_bytes()
    assert digest(p)==info['raw_sha256'][str(f.relative_to(ROOT))]
    return gzip.decompress(p)


def metrics(ordered):
    values=sorted(b-a for a,b in ordered)
    assert all(x>0 for x in values)
    t=max(p[1] for p in ordered)-min(p[0] for p in ordered)
    def q(k):
        i,r=divmod((len(values)-1)*k,100)
        return (values[i]*(100-r)+values[i+1]*r)/100
    return dict(GBps=len(values)*4096/t,p50_ns=q(50),p95_ns=q(95),p99_ns=q(99),
                mean_ns=math.fsum(values)/len(values),span_ns=t,first_ns=ordered[0][1]-ordered[0][0])


def analyze(case,fp,aligned=False):
    f=BASE/'results/pilot-flashlab-002'
    e=BASE/'results/pilot-detailed-001'
    request=raw(f,case,'input').decode().splitlines()
    assert request[0].split()[2]==fp and request[-2:]==['END e037','QUIT']
    assert digest(('\n'.join(request[1:-2])+'\n').encode())==request[0].split()[3]
    traces=[dict(t.split('=') for t in l.split()[1:]) for l in request[1:-2]]
    trace=[tuple(map(int,r.split())) for r in raw(e,case,'input').splitlines()]
    original=[]
    for i,(tx,row) in enumerate(zip(traces,trace,strict=True)):
        page,start,length,ps=row
        assert (start,length)==(0,64)
        assert tx['target']=='HBF_PHYSICAL' and tx['op']=='R' and tx['id']==f'r{i+1}'
        addr=int(tx['addr'])
        assert addr%4096==0 and int(tx['bytes'])==4096
        line=addr>>12
        # 16 channel addresses, 16 planes per die, one die per channel,
        # 2048 blocks per plane, 256 pages per block.
        wire_channel=line>>23
        wire_bank=(line>>19)&15
        wire_row=line & (2**19-1)
        assert wire_row<256
        assert (wire_channel,wire_bank,wire_row)==(page%16,(page//16)%16,page//256)
        ns=int(tx['issue_ns'])
        assert ps==ns*1000 and ns==(i*4096 if case.startswith('balanced-') else 0)
        original.append((page,addr,ns))
    assert len(set(p for p,_,_ in original))==len(original)==512
    assert digest(json.dumps(original).encode())==fp
    assert set(Counter(p%16 for p,_,_ in original).values())=={32}
    def output(target,source):
        if not aligned:
            return raw(source,case,'jsonl')
        control=BASE/'results/ecc-control-001'
        meta=json.loads((control/'run.json').read_text())['source_versions'][target]
        original=json.loads((source/'run.json').read_text())
        assert meta['binary']==original['source_versions']['binary']
        extra=(['--sk-stages','1'] if target=='detailed' else ['--hbf-ecc-decode-latency-ns','100'])
        assert meta['argv'][1:]==original['engine_command'][1:]+extra
        return raw(control,target+'-'+case,'jsonl')
    flash=[json.loads(l) for l in output('flashlab',f).splitlines()]
    external=flash[1]
    assert flash[-1]['end_of_session_drain']['tail_ns']==0
    flash_done={int(r['id'][1:]):r for r in external['transaction_completions']}
    assert len(flash_done)==len(external['transaction_completions'])==512
    dev=external['device_delta']['hbf']
    assert dev['physical_read_bytes']==4096*512 and dev['page_reads']==512 and dev['mapping_lookup_ops']==0
    work=dev['stage_work']
    assert work['array_read_work_ns']==512*2000 and work['ecc_latency_work_ns']==512*(100 if aligned else 250)
    events=[json.loads(x) for x in output('detailed',e).splitlines()]
    detail=inspect(events,[r[:3] for r in trace],dict(channels=16,banks=16,dies=1,cores=1,
                   core_bytes_ns=128,tr_ps=2000000,sk_stages=int(aligned),mode='burst',link_rate=192,qd=512),
                   [r[3] for r in trace])
    assert detail['senses']==512
    event_done={r['id']:r['at_ps']/1000 for r in events if r['kind']=='complete'}
    assert len(event_done)==512
    f_pairs,e_pairs=[],[]
    for n,(page,addr,ns) in enumerate(original,1):
        tx=flash_done[n]
        assert tx['arrival_ns']==ns and tx['logical_bytes']==tx['physical_bytes']==4096
        f_pairs.append((ns,tx['finish_ns']))
        e_pairs.append((ns,event_done[n]))
    lhs=metrics(e_pairs)
    rhs=metrics(f_pairs)
    if aligned:
        for measures in (lhs,rhs):
            del measures['span_ns'],measures['mean_ns']
        rhs['ingress_wait_ns']=work['ingress_queue_wait_work_ns']/512
        rhs['scheduler_wait_ns']=work['scheduler_queue_wait_work_ns']/512
    return {**{'detailed_'+k:v for k,v in lhs.items()},**{'flashlab_'+k:v for k,v in rhs.items()},
            **{k+'_pct':100*(lhs[k]-rhs[k])/rhs[k] for k in ('GBps','p50_ns','p95_ns','p99_ns')}}


if __name__=='__main__':
    for line in (C/'freeze.sha256').read_text().splitlines():
        fp,fn=line.split()
        assert digest((C/fn).read_bytes())==fp
    cases=json.loads((C/'frozen.json').read_text())
    assert sys.argv[1:] in ([],['aligned'])
    tag='aligned' if sys.argv[1:] else 'paired'
    paired=json.loads((C/f'{tag}.json').read_text())
    assert len(cases)==15
    with (C/f'{tag}.csv').open() as stream:
        reported={r['case']:r for r in csv.DictReader(stream)}
    assert set(reported)==set(cases)
    all_rows={}
    for k,fp in cases.items():
        row=analyze(k,fp,tag=='aligned')
        for key,value in row.items():
            assert math.isclose(float(reported[k][key]),value,abs_tol=1e-7),(k,key)
        all_rows[k]=row
    agg={}
    for pattern in ('balanced','burst','hotspot'):
        rows=[r for k,r in all_rows.items() if k.startswith(pattern+'-')]
        assert len(rows)==5
        agg[pattern]={}
        for field,limit in (('GBps',10),('p50_ns',10),('p95_ns',15),('p99_ns',20)):
            metric=field+'_pct'
            ds=[r[metric] for r in rows]
            actual=median(ds)
            bad=sum(abs(item)>limit for item in ds)
            assert math.isclose(actual,paired[pattern]['median'][metric],abs_tol=1e-7)
            assert bad==paired[pattern]['over_line'][field]
            agg[pattern][metric]=[actual,bad]
    print(json.dumps(dict(pairs=len(cases),pages_per_implementation=512*len(cases),median_pct_and_over_line=agg),indent=2))
