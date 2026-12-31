"""Verify required-resource inequalities from independent E025 histograms."""
import csv
from collections import Counter
from itertools import product
import json
import math
from exercise import HERE, sha, write_json
from independent import check, ceil_div


def resources(g, dies, banks, cores, rate, sense, window, split):
    cold_ps = sense + ceil_div(4096000, rate)
    max_load = g['maxima']
    budget = {
        'bank': max_load[f'bank_{dies}_{banks}'] * cold_ps,
        'core': max_load[f'core_{dies}_{banks}_{cores}'] * (cold_ps - sense),
        'mocs': 0, 'request': 0, 'response': 0,
    }
    page_ps = 0
    for ch in range(16):
        tx_ps = command_ps = rx_ps = 0
        for lane in range(1,5):
            pages = g['width'][4*ch+lane-1]
            commands = 16*lane if split else 1
            wire_ps = ceil_div(1024000*lane, 188*commands)
            tx_ps += pages*commands*63
            rx_ps += pages*commands*wire_ps
            first = cold_ps + 163 + wire_ps + 100
            hit = 100 + 163 + wire_ps + 100
            command_ps += pages * (first + (commands-1)*hit)
            page_ps += pages * (first + (commands-1)*wire_ps)
        budget['request'] = max(budget['request'], tx_ps)
        budget['response'] = max(budget['response'], rx_ps)
        budget['mocs'] = max(budget['mocs'], ceil_div(command_ps, window))
    budget['page_qd'] = ceil_div(page_ps,20000)
    return budget


def check_table():
    table, loads = HERE.parent/'analysis/bounds.csv', HERE.parent/'configs/loads.json'
    original = json.loads((HERE/'original.json').read_text())
    provided = json.loads(loads.read_text())
    check(provided['sha256'] == next(v for k,v in original['inputs'].items() if k.endswith('commands.bin')),
          'different E032')
    groups = {(g['kind'], g['idx']):g for g in original['groups']}
    check(len(groups) == 34 == len(provided['groups']) and
          groups == {(g['kind'],g['idx']):g for g in provided['groups']}, 'independent per-geometry loads')
    counts, used = Counter(), set()
    with table.open() as f:
        for row in csv.DictReader(f):
            d,b,c,r,t,m = [int(row[x]) for x in ('dies','banks','cores','core_bytes_ns','tr_ps','mocs')]
            mode = row['mode']
            key = ((d,b),c,r,t,m,mode)
            check(key not in used and int(row['physical_banks']) == 16*d*b and int(row['qd']) == 20000, 'grid')
            used.add(key)
            result = {k:resources(v,d,b,c,r,t,m,mode=='split') for k,v in groups.items()}
            passes = [result['pass',i] for i in (0,1)]
            for i, period in enumerate(passes):
                check(period[row[f'limiting_pass{i}']] == max(period.values()), 'wrong bottleneck')
            for k in passes[0]:
                check(sum(p[k] for p in passes) == int(row[k+'_ps']), k+' subtotal')
            ps = sum(max(p.values()) for p in passes)
            total = sum(max(result['batch',i].values()) for i in range(32))
            check(int(row['total_bound_ps']) == ps, 'time bound')
            check(math.isclose(float(row['qps_upper']), 2048*10**12 / ps, rel_tol=1e-13), 'QPS conversion')
            check(math.isclose(float(row['mean_ms_lower']), total / (32*10**9), rel_tol=1e-13), 'latency conversion')
            ruled_out = int(2048*10**12 < 34000*ps), int(total > 32*10**10)
            check(ruled_out == (int(row['excludes_34k']),int(row['excludes_10ms'])), 'infeasibility test')
            counts[str(ruled_out)] += 1
    grid = product([(4,4),(4,16),(16,16)], [1,4], [16,64,256], [1500000,2720000,20000000],
                   [1,256,16384], ['split','burst'])
    check(used == set(grid), 'condition coverage')
    return dict(groups=len(groups), rows=len(used), excluded_qps_then_latency=counts,
                table_sha=sha(table),loads_sha=sha(loads),original_sha=sha(HERE/'original.json'))


if __name__ == '__main__':
    output = check_table()
    print(output)
    write_json(HERE/'necessary.json',output)
