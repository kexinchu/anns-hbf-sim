"""Evaluate the second, exploratory phase independently of the original comparisons."""
import csv
import gzip
import json
from statistics import median, quantiles

from offers import HERE, samples
from pilot import E, ROOT, check, rel, sha
from paired import LINES, RUN

RUN_ID = 'ecc-control-001'


def main():
    out = E/'results'/RUN_ID
    m = json.loads((out/'run.json').read_text())
    assert m['status']=='completed'
    output = []
    for tag, trace in samples():
        r = dict(case=tag, pattern=tag.split('-')[0])
        for target in RUN:
            p=out/'raw'/f'{target}-{tag}.jsonl.gz'
            assert sha(p)==m['raw_sha256'][rel(p)]
            data=gzip.decompress(p.read_bytes())
            completions=check(data,target,trace)
            if target=='flashlab':
                receipts=[json.loads(line) for line in data.splitlines()]
                stages=receipts[1]['device_delta']['hbf']['stage_work']
                assert stages['ecc_latency_work_ns']==100*len(trace)
                assert receipts[-1]['end_of_session_drain']['quiescence']['verified']
                r['flashlab_ingress_wait_ns']=stages['ingress_queue_wait_work_ns']/len(trace)
                r['flashlab_scheduler_wait_ns']=stages['scheduler_queue_wait_work_ns']/len(trace)
            else:
                assert json.loads(data.splitlines()[0])['decode_ps']==100000
                assert json.loads(data.splitlines()[-1])['decodes']==len(trace)
            lat=[completions[i+1]-ns for i,(_,_,ns) in enumerate(trace)]
            q=quantiles(lat,n=100,method='inclusive')
            r[target+'_first_ns']=lat[0]
            r[target+'_GBps']=4096*len(trace)/max(completions.values())
            for i in (50,95,99):
                r[target+f'_p{i}_ns']=q[i-1]
        for k in LINES:
            r[k+'_pct']=100*(r['detailed_'+k]/r['flashlab_'+k]-1)
        output.append(r)
    with (HERE/'aligned.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=output[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(output)
    groups={}
    for name in ('balanced','burst','hotspot'):
        items=[r for r in output if r['pattern']==name]
        groups[name]=dict(median={k:median(r[k] for r in items) for k in output[0] if k not in ('case','pattern')},
                          over_line={k:sum(abs(r[k+'_pct'])>limit for r in items) for k,limit in LINES.items()})
    print(json.dumps(groups,indent=2))


if __name__=='__main__':
    main()
