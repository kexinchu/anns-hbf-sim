"""Audit all fields of the published ledger table against independent reports."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
from math import isclose
from statistics import median
import zipfile

from ledger import ROOT, H, N, T, digest


def read(p):
    return json.loads(p.read_text())


def close(a, b):
    assert isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-9), (a, b)


def audit(folder):
    archive = folder / 'ledgers.zip'
    pooled = read(folder / 'pooled.json')
    assert digest(archive) == pooled['sha256']
    with (folder / 'summary.csv').open(newline='') as f:
        tab = list(csv.DictReader(f))
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert len(names) == len(set(names)) and z.testzip() is None
        for name in names:
            data = z.read(name)
            assert (ROOT / name).resolve().is_relative_to(H.parent)
            assert hashlib.sha256(data).hexdigest() == digest(ROOT / name), name
        i = 0
        for policy, source in (('resident', 'matrix-001'), ('residual', 'residual-001'), ('stable', 'stable-ledger-001')):
            independent = read(H / (source + '.json'))
            recorded = H.parent / 'results' / independent['run'] / 'run.json'
            assert digest(recorded) == independent['manifest_sha256']
            assert str(recorded.relative_to(ROOT)) in names
            score = read(H / ('score-004.json' if policy == 'stable' else 'score-003.json'))
            for arm in independent['models']:
                arb = 'bank' if arm['strict'] else 'plane'
                tr = arm['tr_us']
                aggregate = pooled['cases'][i // 2]
                expected = (policy, arb, tr)
                assert (aggregate['policy'], aggregate['arbitration'], aggregate['tr']) == expected
                close(aggregate['pooled_qps'], arm['pooled_qps'])
                both = True
                for rep, one in enumerate(arm['passes']):
                    row = tab[i]
                    i += 1
                    assert (row['policy'], row['arbitration'], int(row['tr_us'])) == expected
                    assert int(row['rep']) == rep == one['rep']
                    assert int(row['wall_ticks']) == one['ticks']
                    for col in ('qps', 'mean_ms', 'p99_ms', 'budget_slack_us'):
                        close(row[col], one[col])
                    assert int(row['hits']) == score['hits'][rep] == 9742
                    assert int(row['score_peak_bytes']) == score['peak_standalone_job_bytes'] <= 7 * 2**30
                    close(row['payload_GBs'], N * 4096 * 3000 / one['ticks'])
                    for field, external in (('front', 'front'), ('pre', 'cq'), ('post', 'post'),
                                            ('congestion', 'contention'), ('wait', 'wait'), ('score', 'base')):
                        close(row[external + '_ms'], one['parts_ticks'][field] / T)
                    passes = one['meets_38000'] and one['meets_mean']
                    assert row['passes'] == str(passes)
                    both &= passes
                assert aggregate['both_pass'] == both
        assert i == len(tab) == 16 and len(pooled['cases']) == 8
        # Pricing deliberately reuses the same measured answer-return treatment
        # for both orderings. Compare the later independent sample descriptively.
        def return_obs(run, rep):
            path = H.parent / 'results' / run / 'raw/return.csv'
            assert str(path.relative_to(ROOT)) in names
            with path.open(newline='') as f:
                vals = [r for r in csv.DictReader(f) if int(r['rep']) == rep and int(r['trial']) >= 0]
            assert len(vals) == 48 and all(int(r['bytes']) == 5120 for r in vals)
            return [median(float(r['wall_ms'])*1000 for r in vals if int(r['batch']) == batch) for batch in range(16)]
        changes = []
        for rep in (0, 1):
            a, b = (return_obs(run, rep) for run in ('score-003', 'score-004'))
            changes.append(dict(rep=rep, charged_sum_us=sum(a), later_sample_sum_us=sum(b),
                                gross_difference_us=sum(abs(x-y) for x, y in zip(a, b, strict=True))))
    print(json.dumps(dict(archive_sha256=digest(archive), members=len(names), rows=len(tab),
                       aggregates=len(pooled['cases']), later_return_sample=changes), indent=2))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('requires assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    audit(parser.parse_args().folder.resolve())
