#!/usr/bin/env python3
"""Reproducible descriptive tables; inference belongs to the independent audit."""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--results-root', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--certified-analysis', type=Path, help='Completed independent byte audits')
a = p.parse_args()
selection = json.loads((a.results_root / 'final-v1-selection.json').read_text())
rows = [json.loads(x) for x in (a.results_root / 'final-v1-test/rows.jsonl').read_text().splitlines()]
assert json.loads((a.results_root / 'final-v1-test/complete.json').read_text())['successful'] == len(rows)
a.output.mkdir(parents=True, exist_ok=True)
storage = {}
for key, definition in selection['selected'].items():
    fp = selection['runtime_fingerprints']['test:' + key + ':timing']
    family = definition['case']['family']
    files = []
    for f in fp['files']:
        if family == 'aisaq':
            take = 'index' in f['roles']
        elif family == 'pipeann':
            take = 'index_including_nav_and_codec' in f['roles']
        else:
            take = 'page_index_directory' in f['roles']
            if take and '_nav' in Path(f['path']).name:
                take = f['path'].startswith(fp['case_binding']['nav_prefix'])
        if take:
            files.append({k: f[k] for k in ['path', 'size', 'sha256']})
    storage[key] = dict(family=family, index_bytes=sum(f['size'] for f in files), files=files)
table = []
if a.certified_analysis:
    pipe = {v['selected_key']: v for v in json.loads((a.certified_analysis / 'pipe-final-summary.json').read_text())['configurations']}
    page = json.loads((a.certified_analysis / 'pagesearch/ALL_CASES.json').read_text())
for cell in selection['cells']:
    key = cell['selected_key']
    rs = sorted([r for r in rows if r['case']['features'].get('selected_key') == key],
                key=lambda r: r['case']['features']['block'])
    assert [r['case']['features']['block'] for r in rs] == [1, 2, 3, 4, 5]
    assert all(r['exit_code'] == 0 and r['asset_verification_pass'] and 'validation_error' not in r for r in rs)
    qps = [r['summary']['qps'] for r in rs]
    recalls = [r['summary']['recall_at_10'] for r in rs]
    rss = max(r['peak_rss_kib'] for r in rs) / 1024
    row = {k: cell[k] for k in ['family', 'threads', 'budget_mib', 'target', 'selected_key']}
    row.update(qps_median=st.median(qps), qps_min=min(qps), qps_max=max(qps),
               recall_min=min(recalls), recall_max=max(recalls), peak_rss_mib=rss,
               median_run_mean_wrapper_us=st.median(r['summary']['mean_wrapper_us'] for r in rs),
               median_run_p99_wrapper_us=st.median(r['summary']['p99_wrapper_us'] for r in rs),
               index_bytes=storage[key]['index_bytes'],
               eligible=min(recalls) + 1e-12 >= cell['target'] and rss <= cell['budget_mib'])
    row.update({'qps_block_' + str(i + 1): q for i, q in enumerate(qps)})
    if a.certified_analysis:
        if cell['family'] == 'aisaq':
            audits = [json.loads((a.certified_analysis / 'aisaq/bytes' / r['id'] / 'summary.json').read_text()) for r in rs]
            assert all(v['complete'] and v['queries'] == 1024 for v in audits)
            byte_values = [v['graph_requested_bytes_mean'] for v in audits]
        elif cell['family'] == 'pipeann':
            byte_values = [v['bytes_per_query'] for v in sorted(pipe[key]['timing'], key=lambda v: v['block'])]
        else:
            byte_values = page[key]['test1024_five_blocks']['actual_submitted_bytes']['values']
        assert len(byte_values) == 5
        row.update(host_read_bytes_per_query_median=st.median(byte_values),
                   host_read_bytes_per_query_min=min(byte_values),
                   host_read_bytes_per_query_max=max(byte_values))
    table.append(row)
with (a.output / 'all_cells.csv').open('w') as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
(a.output / 'all_cells.json').write_text(json.dumps(table, indent=2) + '\n')
(a.output / 'index_storage.json').write_text(json.dumps(dict(
    scope='Persisted native serving index with selected navigator and codec; no corpus source, runtime libraries or exported cache rankings. Disk capacity is reported, not equalized. Per-run RSS is observed, not enforced.',
    points=storage), indent=2) + '\n')
print(json.dumps(dict(cells=len(table), eligible=sum(r['eligible'] for r in table))))
