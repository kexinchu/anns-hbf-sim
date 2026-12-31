"""Extract the historical six-term clock and memory evidence without executing archived code."""
import argparse
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from check_schedule import TICKS_MS, frozen, require
from export import C, HERE, read, sha


def extract(tree):
    fingerprints = {}
    manifest = json.loads((HERE / 'input-001.json').read_bytes())
    package = HERE / manifest['archive']
    require(sha(package) == manifest['sha256'], 'Archive digest')
    with ZipFile(package) as z:
        prior = json.loads(z.read('raw/source_hashes.json'))

    def source(run, name, *, code=False, tile=False):
        sub = C['reference_experiment' if tile else 'source_experiment']
        folder = tree / 'experiments' / sub
        root = folder / 'results' / run
        metadata = root / 'run.json'
        signed = json.loads(metadata.read_bytes())
        require(signed['status'] == 'completed' and signed['exit_code'] == 0, run)
        path = folder / 'code' / name if code else root / 'raw' / name
        signed_hash = signed['source_versions']['sha256'] if code else signed['raw_sha256']
        for item in (path, metadata):
            key = str(item.relative_to(tree))
            digest = sha(item)
            if item == path:
                require(digest == signed_hash[key], key)
            if key in prior:
                require(digest == prior[key], key)
            fingerprints[key] = digest
        return path

    for run, filename in (
        ('design-l2range-001', 'design_range_clock.py'),
        ('design-l2range-001', 'design_l2clock.py'),
        ('host-gemmclock-001', 'host_bankclock.py'),
        ('host-routegemm-002', 'host_routegemm.py'),
        ('host-tilegraph-001', 'host_tilegraph.py'),
        ('host-front-001', 'host_front.py'),
        ('host-rangescore-001', 'design_score.py'),
    ):
        source(run, filename, code=True)
    source('native-001', 'native_consume.py', code=True, tile=True)
    source('guard-closure-001', 'scheduled_consume.py', code=True, tile=True)

    ledger = []
    with np.load(source(C['source_run'], 'timeline.npz'), allow_pickle=False) as trace:
        for rep in range(2):
            bills, base = frozen(rep)
            rows = trace[f"{C['mode']}_{rep}"]
            values = np.rint(rows*TICKS_MS).astype(np.int64)
            costs = dict(front=0, pre=0, score_free=0, score_penalty=0, post=0, wait=0)
            for row, t in zip(rows, values, strict=True):
                b, j = int(row[0])-16*rep, int(row[1])
                bill = bills[2*b+j]
                pre, post = int(t[8]-t[7]), int(t[10]-t[9])
                front = int(t[4]-t[3]) if not j else 0
                require((front, pre, post, t[16], t[17]) == (
                    bill.front_ticks, bill.pre_ticks, bill.post_ticks, bill.free_ticks, bill.busy_ticks),
                    f'Fee mismatch at {b}, {j}')
                require(t[9]-t[8] == t[12]+t[16], f'Score decomposition at {b}, {j}')
                costs['front'] += front
                costs['pre'] += pre
                costs['score_free'] += int(t[16])
                costs['score_penalty'] += int(t[12])
                costs['post'] += post
                costs['wait'] += int(t[11])
            total = sum(costs.values())
            require(total == round(base['baseline_wall_ms']*TICKS_MS), f'Wall time {rep}')
            qps = base['queries']*1000*TICKS_MS/total
            require(math.isclose(qps, base['baseline_qps'], rel_tol=1e-14), f'QPS {rep}')
            ledger.append(dict(rep=rep, ticks=costs, wall_ticks=total, qps=qps))

    layout = json.loads(source('design-layout-001', 'layout.json').read_bytes())
    n = layout['heads']
    require(n == 111727, 'Head count')
    reserve = dict(landing=2*524288*4096, pair_allowance=2*256*2**20,
                   fixed_allowance=640*2**20, fixed_bytes=300_000_000,
                   matrices=2*n*512*4, head_records=3*n*16)
    total = sum(reserve.values())
    grid = read(source('design-l2range-001', 'summary.csv'))
    plain = [r for r in grid if r['key'] in ('plain_w16384_0', 'plain_w16384_1')]
    require(len(plain) == 2 and all(float(r['envelope_GiB']) == total/2**30 and
            int(float(r['peak_page_credit'])) == 2*524288 for r in plain), 'Budget source')
    front = [int(r['peak_bytes']) for r in read(source('host-front-001', 'checks.csv')) if r['mode'] == 'plain']
    log = source('host-rangescore-001', 'stdout.log').read_text()
    score = [int(all_mem)-int(free) for free, all_mem in re.findall(r'memory \((\d+), (\d+)\)', log)]
    require((len(front), len(score)) == (32, 16), 'Unexpected GPU sample count')
    native = json.loads(source('native-001', 'meta.json', tile=True).read_bytes())
    guard = json.loads(source('guard-closure-001', 'closure.json', tile=True).read_bytes())
    require(guard['expected_batches'] == 32, 'Consumption fixture')
    peaks = dict(front_plain_max_sample_B=max(front), rangescore_batch_end_max_sample_B=max(score),
                 compact_ring_consumer_B=native['peak_device_bytes'],
                 separate_guarded_consumer_B=guard['peak_working_device_B'])
    return dict(ledger=ledger, budget=dict(allowances_B=reserve, total_B=total, limit_B=7*2**30,
                slack_B=7*2**30-total, total_GiB=total/2**30), separate_observations=peaks,
                combined_peak_available=False, sha256=fingerprints)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--tree', type=Path, default=Path(C['source_tree']))
    cli.add_argument('--write', action='store_true', help='Create historical.json once, never overwrite')
    args = cli.parse_args()
    data = extract(args.tree)
    path = HERE / 'historical.json'
    if args.write:
        with path.open('x') as stream:
            json.dump(data, stream, indent=2)
            stream.write('\n')
    require(data == json.loads(path.read_bytes()), 'Archived clock or budget mismatch')
    print('Original time decomposition, budget and separate GPU observations verified.')
