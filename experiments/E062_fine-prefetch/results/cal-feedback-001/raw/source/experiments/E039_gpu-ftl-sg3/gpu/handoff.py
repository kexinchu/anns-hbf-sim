"""Recheck the completed T142 data chain and print a compact evidence manifest."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from reference import ROOT, HERE, sha

RESULTS = HERE.parent/'results'


def read(rid, name):
    folder = RESULTS/rid
    data = json.loads((folder/'run.json').read_text())
    assert data['status']=='completed' and data['exit_code']==0
    path = folder/'raw'/name
    assert sha(path)==data['raw_sha256'][str(path.relative_to(ROOT))]
    return path


def obj(rid, name):
    return json.loads(read(rid, name).read_text())


def verify_streams():
    suite = {}
    for rid, expect in [('matrix-001',12), ('residual-001',2), ('stable-001',2),
                        ('live-003',1), ('live-004',1), ('live-005',1), ('live-006',1)]:
        folder = HERE/('ack-live-001' if rid=='live-003' else f'ack-{rid}')
        record = json.loads((folder/'summary.json').read_text())
        checks = folder/'checks.json'
        assert record['status']=='completed' and record['cases']==expect
        assert sha(checks)==record['sha']
        data = json.loads(checks.read_text())
        assert len(data)==expect
        for row in data:
            case = Path(row['case']).resolve().relative_to(RESULTS/rid/'raw')
            assert row['pages']==11559448 and not row['errors']
            assert row['ack_sha']==sha(read(rid, case/'ack.u32'))
            assert row['groups_sha']==sha(read(rid, case/'groups.csv'))
            assert len(row['first'])==len(row['last'])==32
        suite[rid] = dict(streams=expect, pages=expect*11559448, checks_sha=record['sha'])
    assert sum(s['streams'] for s in suite.values()) == 20
    return suite


def payloads():
    checks = {}
    for rid, rep, stable in [('live-004',1,False), ('live-005',0,False), ('live-006',0,True)]:
        live, raw = obj(rid,'live.json'), obj(rid,'payload.json')
        assert live['rep']==rep and live.get('frozen',True) is (not stable)
        assert live['ctrl'][:3]==[11559448,11559448,0] and live['controller']==0
        assert live['cuda_graph_launches']==1 and raw['gpu_score_epochs']==[31,32]
        device = HERE/('stable-001' if stable else 'device-001')
        ranks = HERE/('device-001/production.npz' if stable else 'reference-001/inputs.npz')
        assert live['input_sha256']==sha(ranks)
        assert live['expected_sq_sha256']==sha(device/f'commands{rep}.bin')==sha(read(rid,'consumed.bin'))
        assert raw['device_pages']==live['completions'] and sum(raw['device_pages'])==11559448
        assert raw['payload_bytes']==11559448*4096 and raw['peak_bytes']<=7*2**30
        assert raw['ordered_keys']==10240 and raw['hits']==9742
        actual = np.load(read(rid,'keys.npy'))
        with np.load(read('score-004' if stable else 'score-003','keys.npz')) as scored:
            expected = np.stack([scored[f'keys{k:02}'] for k in range(rep*16,rep*16+16)])
        np.testing.assert_array_equal(actual, expected)
        assert hashlib.sha256(actual).hexdigest()==raw['ordered_sha256']
        price = read('price-stable-001','resident/fees.csv') if stable else (
            ROOT/'experiments/E038_anns-sg3-replay/results/input-001/raw/fees.csv')
        assert live['fees_sha256']==sha(price)
        if stable:
            assert sha(read(rid,'groups.csv'))==sha(read('stable-001','plane-2-r0/groups.csv'))
            assert sha(read(rid,'ack.u32'))==sha(read('stable-001','plane-2-r0/ack.u32'))
        checks[rid] = dict(rep=rep, stable=stable, ordered_sha=raw['ordered_sha256'],
                           ordered_keys=raw['ordered_keys'], hits=raw['hits'], sq_sha=live['expected_sq_sha256'],
                           peak_bytes=raw['peak_bytes'], payload_bytes=raw['payload_bytes'])
    assert len({row['ordered_sha'] for row in checks.values()})==1
    return checks


def modeled():
    cases = {}
    for rid in ('matrix-001', 'residual-001', 'stable-001'):
        labels = [(a,tr) for a in ('plane','bank') for tr in (2,3,4)] if rid=='matrix-001' else [('plane',2)]
        for a,t in labels:
            table = []
            for rep in range(2):
                tag = f'{a}-{t}-r{rep}'
                stats = obj(rid, f'{tag}/stats.json')
                with read(rid, f'{tag}/groups.csv').open() as fp:
                    groups = [row for row in csv.DictReader(fp) if row['group']=='1']
                assert len(groups)==16 and max(int(r['end']) for r in groups)==stats['wall_ticks']
                mean = sum(int(r['end'])-int(r['admit']) for r in groups)/16/3e9
                table.append(dict(rep=rep, qps=1024*3e12/stats['wall_ticks'], mean_batch_ms=mean))
            cases[f'{rid}/{a}-{t}'] = table
    return cases


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('run without -O')
    result = dict(task='T142', audit=verify_streams(), payload=payloads(), modeled_qps=modeled())
    files = [*HERE.glob('*.py'), *ROOT.glob('src/gpu_ftl*'), ROOT/'tests/gpu_ftl.cpp']
    result['code'] = {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}
    print(json.dumps(result, indent=2))
