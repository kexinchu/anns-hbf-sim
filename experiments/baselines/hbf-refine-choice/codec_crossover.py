"""Recompute the fixed-producer, cold-page tradeoff from native cuVS logs."""
import csv
import json
from pathlib import Path

source = Path(__file__).resolve().parents[1] / 'hbf-anns-gate1-2026-11-12'
rows = list(csv.DictReader((source / 'gpu_configurations.csv').open()))
builds = json.loads((source / 'gpu_results.json').read_text())['builds']
arms = []
for codec in ('rabitq4', 'rabitq7'):
    pool = [r for r in rows if r['codec'] == codec and r['probes'] == '1024']
    tune = min((r for r in pool if r['split'] == 'tune' and float(r['mean_recall']) >= .95),
               key=lambda r: (float(r['mean_raw_pages']), int(r['width'])))
    val, test = [next(r for r in pool if r['width'] == tune['width'] and r['split'] == split)
                 for split in ('validation', 'test')]
    assert all(float(r['mean_recall']) >= .95 for r in (val, test))
    arms.append(dict(codec=codec, width=int(test['width']), recall=float(test['mean_recall']),
                     index_B=next(b['serialized_bytes'] for b in builds if b['name'] == codec),
                     gpu_us_q=1e6*float(test['search512_wall_s_median'])/int(test['queries']),
                     pages_q=float(test['mean_raw_pages'])))
a,b=arms
assert b['pages_q'] == 0
print(json.dumps(dict(arms=arms,serial_us_page=(b['gpu_us_q']-a['gpu_us_q'])/a['pages_q'],
                      overlapped_us_page=b['gpu_us_q']/a['pages_q']),indent=2))
