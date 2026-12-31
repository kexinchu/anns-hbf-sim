"""Paired 2 ns arrival diagnostic. Keep the simultaneous-arrival result separate."""
from pilot_review import BASE,C,raw,metrics,digest
from events import inspect
from statistics import median
from math import isclose
import json

D=BASE/'results/ingress-001'
B=BASE/'results/ecc-control-001'
ORIG_F=BASE/'results/pilot-flashlab-002'
ORIG_D=BASE/'results/pilot-detailed-001'

def case(name,fp):
    tag='flashlab-'+name
    src=raw(ORIG_F,name,'input').decode().splitlines()
    new=raw(D,tag,'input').decode().splitlines()
    assert len(src)==len(new)==515 and src[0].split()[2]==fp and src[-2:]==new[-2:]
    assert digest(('\n'.join(new[1:-2])+'\n').encode())==new[0].split()[3]
    old=[tuple(map(int,l.split())) for l in raw(ORIG_D,name,'input').splitlines()]
    rows=[tuple(map(int,l.split())) for l in raw(D,'detailed-'+name,'input').splitlines()]
    representation=[]
    for i,(s,v,first,second) in enumerate(zip(src[1:-2],new[1:-2],old,rows,strict=True)):
        assert v==s.replace('issue_ns=0 ',f'issue_ns={2*i} ')
        assert first[3]==0 and second==(*first[:3],i*2000)
        addr=int(v.split('addr=')[1].split()[0])
        representation.append((first[0],addr,i*2))
    assert digest(json.dumps(representation).encode())==new[0].split()[2]
    assert digest(json.dumps([(p,a,0) for p,a,_ in representation]).encode())==fp
    base=json.loads(raw(B,tag,'jsonl').splitlines()[1])
    flash=json.loads(raw(D,tag,'jsonl').splitlines()[1])
    times=[]
    for point,step in [(base,0),(flash,2)]:
        entries=point['transaction_completions']
        c={int(p['id'][1:])-1:p for p in entries}
        assert len(c)==len(entries)==512
        assert all(c[i]['arrival_ns']==i*step for i in range(512))
        times.append([c[i]['finish_ns'] for i in range(512)])
    stages=lambda p:p['device_delta']['hbf']['stage_work']
    assert stages(base)['ingress_queue_wait_work_ns']==sum(range(0,1024,2))==511*512
    assert stages(flash)['ingress_queue_wait_work_ns']==0
    assert times[0]==times[1]
    events=[json.loads(x) for x in raw(D,'detailed-'+name,'jsonl').splitlines()]
    inspect(events,[t[:3] for t in rows],dict(timed=1,sk_stages=1,qd=512,tr_ps=2000000,
            core_bytes_ns=128,channels=16,banks=16,cores=1,dies=1,link_rate=192),[t[3] for t in rows])
    done={r['id']-1:r['at_ps']/1000 for r in events if r['kind']=='complete'}
    offers=range(0,1024,2)
    ref=metrics(list(zip(offers,times[1],strict=True)))
    sim=metrics([(t,done[i]) for i,t in enumerate(offers)])
    results=dict(ingress_ns=0,scheduler_ns=stages(flash)['scheduler_queue_wait_work_ns']/512)
    for k,field in [('GBps','GBps'),('p50_ns','P50_ns')]:
        results['flashlab_'+field]=ref[k]
        results['detailed_'+field]=sim[k]
        results[field+'_pct']=(sim[k]-ref[k])*100/ref[k]
    return results

def main():
    m,b=[json.loads((x/'run.json').read_bytes())['source_versions'] for x in [D,B]]
    for k in ('flashlab','detailed'):assert m[k]==b[k]
    frozen=json.loads((C/'frozen.json').read_bytes())
    output={name:case(name,fp) for name,fp in frozen.items() if name.startswith('burst-')}
    r=json.loads((C/'ingress.json').read_bytes())
    assert set(output)==set(r['by_case']) and len(output)==5
    fields=next(iter(output.values()))
    values={k:median(row[k] for row in output.values()) for k in fields}
    for rows,refs in [(output,r['by_case']),({'med':values},{'med':r['median']})]:
        for name,row in rows.items():
            for k,v in row.items():assert isclose(v,refs[name][k],abs_tol=1e-8)
    return dict(per_implementation_pages=2560,flash_absolute_completion_matches=2560,
                mean_flash_ingress_before_ns=511,median=values,
                max_abs_GBps_pct=max(abs(x['GBps_pct']) for x in output.values()),
                max_abs_P50_pct=max(abs(x['P50_ns_pct']) for x in output.values()))

if __name__=='__main__':print(json.dumps(main(),indent=2))
