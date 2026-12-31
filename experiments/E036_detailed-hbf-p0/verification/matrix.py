"""Audit every archived A-case independently, including input binding and derived CSV."""
import csv
import gzip
import json
import math
import struct
import sys
from collections import Counter
from itertools import product
from exercise import HERE, ROOT, sha, write_json
from independent import audit, check, ceil_div


def select_span(first):
    src = ROOT/'experiments/E025_shared-page/results/gpu-001/raw'
    with (src/'old.pages.i32').open('rb') as pages, (src/'masks.u8').open('rb') as masks:
        pages.seek(first*4)
        masks.seek(first)
        out = []
        for p, mask in zip(struct.unpack('<64i',pages.read(256)),masks.read(64),strict=True):
            lanes = [j for j in range(4) if mask & (1 << j)]
            out.append((p,min(lanes)*16,(max(lanes)-min(lanes)+1)*16))
        return out


def verify(name):
    exp = HERE.parent
    run, table = exp/'results'/name, exp/'analysis'/(name+'.csv')
    original = json.loads((HERE/'original.json').read_text())
    first = sum(original['groups'][0]['width'])
    spans = {'prefix':select_span(0), 'holdout':select_span(first)}
    raw = run/'raw'
    info = json.loads((run/'run.json').read_text())
    check(info['exit_code'] == 0 and info['source_versions']['binary'] == sha(raw/'hbf_detailed_read'), 'run source')
    with table.open() as f:
        rows = {r['name']:r for r in csv.DictReader(f)}
    checks, repeats, shape = {}, {}, set()
    for line in (raw/'cases.jsonl').read_text().splitlines():
        case = json.loads(line)
        key, options = case['name'], case['argv']
        file = raw/(key+'.jsonl.gz')
        payload = gzip.decompress(file.read_bytes())
        check(key not in checks, 'repeated run key')
        if case['expected_failure']:
            check(case['returncode'] == 1 and case['stderr'] and not payload, 'invalid negative case')
            checks[key] = {'rejection':case['stderr'].strip()}
            continue
        check(case['returncode']==0 and not case['stderr'], 'failed scenario')
        profile = {k[2:].replace('-', '_'): (v if k == '--mode' else int(v))
                   for k, v in zip(options[::2], options[1::2], strict=True)}
        trace = [tuple(item) for item in case['ranges']]
        family = key.split('-')[0]
        if family in ('cold','hot'):
            check(trace == [(p if family=='cold' else p%2, 3, 2) for p in range(64)], 'synthetic input')
            shape.add((family, *(profile[k] for k in ('banks','tr_ps','core_bytes_ns','cores','mocs'))))
        if family in spans:
            check(trace == spans[family], 'real-world span mismatch')
        if family == 'boundary':
            previous = repeats.setdefault(key[:-2],payload)
            check(payload == previous, 'non-repeatable output')
        ev = [json.loads(s) for s in payload.splitlines()]
        metrics = audit(ev, trace, profile)
        if family in ('cold','hot'):
            check(metrics['senses'] == (64 if family=='cold' else 2), 'unexpected cold/hot count')
        cfg, report = ev[0], rows[key]
        begin = {r['id']:r['at_ps'] for r in ev if r['kind']=='submit'}
        finish = [r for r in ev if r['kind']=='complete']
        durations = sorted(r['at_ps']-begin[r['id']] for r in finish)
        count = Counter((r['ch'],r['bank'],r['die']) for r in ev if r['kind']=='sense-issue')
        bank_bound = max(count.values())*(cfg['tr_ps']+ceil_div(4096000,cfg['core_bytes_ns']))
        calculated = dict(elapsed_ps=metrics['elapsed_ps'],commands=metrics['commands'],
                          senses=metrics['senses'],cache_hits=metrics['hits'],peak_qd=metrics['peak_qd'],
                          peak_host=metrics['peak_host'],peak_device=metrics['peak_accepted'],
                          peak_egress_bytes=metrics['peak_egress'], useful_bytes=metrics['bytes'],
                          bank_bound_ps=bank_bound,core_bound_ps=metrics['bounds_ps'][1],
                          return_bound_ps=metrics['bounds_ps'][2],mean_ps=sum(durations)/len(durations),
                          useful_GBs=metrics['bytes']*1000/metrics['elapsed_ps'],
                          order_changes=sum(j+1!=r['id'] for j,r in enumerate(finish)),
                          core_wait_ps=sum(r['start_ps']-r['at_ps'] for r in ev if r['kind']=='core'))
        for p in (50,95,99):
            calculated[f'p{p}_ps'] = durations[ceil_div(len(durations)*p,100)-1]
        for field,value in calculated.items():
            check(math.isclose(float(report[field]),value,rel_tol=1e-12), key+' '+field)
        checks[key] = {'raw_hash':sha(file), **calculated}
    expected = product(['cold','hot'],[1,4],[1500000,20000000],[2,64],[1,2],[1,256])
    check(shape == set(expected), 'incomplete factorial')
    check(len(rows)==92 and len(checks)==102 and len(repeats)==2, 'unexpected run population')
    return dict(csv_sha=sha(table), manifest_sha=sha(raw/'cases.jsonl'), cases=checks)


if __name__=='__main__':
    result = verify(sys.argv[1])
    write_json(HERE/(sys.argv[1]+'.json'),result)
    print(sys.argv[1],len(result['cases']),'cases')
