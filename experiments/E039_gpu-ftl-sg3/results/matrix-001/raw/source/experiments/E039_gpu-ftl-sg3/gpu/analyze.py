"""Offline compact cross-checks for the immutable T142 measurements."""
import csv
from pathlib import Path
import json
from statistics import median
from reference import sha, HERE, ROOT


def rows(file):
    with file.open() as fp:
        return list(csv.DictReader(fp))


def main():
    ref = HERE/'reference-001'
    device = HERE/'device-001'
    gpu = json.loads((device/'summary.json').read_text())
    cpu = json.loads((ref/'summary.json').read_text())
    assert gpu['status'] == 'completed' and len(gpu['cases']) == 8
    for base, info in ((ref, cpu), (device, gpu)):
        for name, digest in info['outputs'].items():
            assert sha(base/name) == digest
    for name, digest in gpu['code'].items():
        assert sha(ROOT/name) == digest, name
    assert gpu['inputs_sha'] == sha(ref/'inputs.npz')
    assert sum(item['pages'] for item in cpu['groups']) == 2*11559448
    assert all(cpu['outputs'][f'commands{i}.bin'] == r['sha'] for i,r in enumerate(gpu['frozen']))
    assert gpu['stable'][0]['sha'] == gpu['stable'][1]['sha']
    assert gpu['outputs']['ranges.npz'] == next(x for p,x in cpu['source_sha256'].items() if p.endswith('/sq.npz'))
    trials = rows(device/'trials.csv')
    charges = rows(device/'cost.csv')
    assert len(trials) == 16 and len(charges) == 512
    metrics = []
    for mode in ('resident', 'staged'):
        for rep in range(2):
            def pick(table):
                return [r for r in table if r['mode']==mode and int(r['rep'])==rep and int(r['trial'])>=0]
            raw, sample = pick(trials), pick(charges)
            assert len(raw)==3 and len(sample)==96
            assert all(int(r['scalar_waits']) == (16 if mode=='staged' else 0) for r in raw)
            sums = {}
            for key in ('front_ns', 'publish_ns', 'drain_ns', 'slot_ns'):
                sums[key] = int(sum(median(int(r[key]) for r in sample
                    if int(r['batch'])==k and int(r['group'])==j) for k in range(16) for j in range(2)))
            metrics.append(dict(mode=mode, rep=rep, **sums,
                                cuda_ms=median(float(r['cuda_ms']) for r in raw),
                                wall_ms=median(int(r['wall_ns']) for r in raw)*1e-6))
    footprint = {m: sum(gpu[m].values()) for m in ('memory', 'stable_memory')}
    ties = [sum(item['changed_ties'] for item in cpu['groups'] if item['batch']//16 == rep) for rep in range(2)]
    result = dict(metrics=metrics, allocated_bytes=footprint, changed_ties=ties, cases=list(gpu['cases']))
    ablation = HERE/'ablation-001'
    if (ablation/'summary.json').exists():
        summary = json.loads((ablation/'summary.json').read_text())
        assert summary['status']=='completed' and sha(ablation/'ablation.csv')==summary['sha']
        result['ablation_ms'] = summary['medians_ms']
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('run without -O')
    main()
