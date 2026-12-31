"""Check T201's proposed cells against archived measurements. Does not run the benchmark."""
import csv
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
data = here.parents[2] / 'experiments/laion-ivf-rabitq/scale256/figure'


def rows(name):
    with (data / name).open(newline='') as f:
        return list(csv.DictReader(f))


def pair(row, winner=False):
    rate = f"{float(row['completed_qps']):,.0f}"
    if winner:
        rate = r'\textbf{' + rate + '}'
    return [rate, f"{float(row['mean_ms']):.2f}"]


base = {(int(r['size_m']), r['system']): r for r in rows('strong_scale.csv')}
hbf = [r for r in rows('cube_live_summary.csv')
       if (r['design'], r['policy'], r['workers'], r['passed']) == ('fixed', 'natural', '2', 'True')]
trials = rows('cube_live_trials.csv')
drive = [r for r in rows('nvme_30m_load_trials.csv')
         if r['device'] == 'ZHITAI Ti600 1TB' and r['phase'] in ('matched80', 'confirmation')]
assert Counter(r['phase'] for r in drive) == {'confirmation': 30, 'matched80': 6}
assert all(r['both_trials_pass'] == 'False' for r in drive)
example = sorted((float(r['completed_qps']), float(r['lat_ms'])) for r in drive
                 if r['method'] == 'sync CPU' and round(float(r['nominal_qps']), 2) == 51.60)
assert [(round(q, 2), round(ms, 2)) for q, ms in example] == [(49.42, 10.96), (56.20, 9.58)]
assert f'{30e6 * 1024 / 2**30:.2f}' == '28.61'
assert f'{30e6 * (1024 + 472) / 2**30 - 7:.2f}' == '34.80'
tex = (here / 'tables/storage.tex').read_text()
observed = [line.removesuffix(r'\\').strip().split('&') for line in tex.splitlines() if line.startswith('LAION-')]
assert len(observed) == 3
for size, table_row in zip((1, 10, 30), observed):
    best = max((r for r in hbf if int(r['size_m']) == size), key=lambda r: float(r['offered_qps']))
    keys = ('size_m', 'design', 'policy', 'workers', 'b', 'offered_qps')
    runs = [r for r in trials if all(r[k] == best[k] for k in keys)]
    assert len(runs) == len({r['seed'] for r in runs}) == 2
    for r in runs:
        assert r['passed'] == 'True' and float(r['seconds']) == 8
        assert float(r['completed_qps']) >= 0.975 * float(r['realized_offered_qps'])
        assert max(float(r['mean_ms']), float(r['late_mean_ms'])) <= 10
    for metric in ('completed_qps', 'mean_ms', 'recall'):
        assert isclose(mean(float(r[metric]) for r in runs), float(best[metric]))
    configs = [base[size, tier] for tier in ('vram-exact', 'dram', 'nvme')] + [best]
    winner = max((r for r in configs if r['completed_qps']), key=lambda r: float(r['completed_qps']))
    expected = [f'LAION-{size}M', f"{100*float(best['recall']):.2f}" + r'\%']
    for r in configs:
        if r.get('recall'):
            assert float(r['recall']) == float(best['recall'])
        if r['completed_qps']:
            assert r is best or r['status'] == 'qualified'
            expected += pair(r, r is winner)
        else:
            name = {'DRAM capacity': 'No fit', 'VRAM capacity': 'No fit', 'no passing load': 'No pass'}[r['status']]
            expected += [r'\multicolumn{2}{c}{' + name + '}']
    assert [v.strip() for v in table_row] == expected, (table_row, expected)
    print(f"{size}M  recall={expected[1]}  HBF={pair(best)}  both trials qualified")
print('PASS  12 cells, 3 recall values, throughput leaders, NVMe confirmation, capacity bound')
