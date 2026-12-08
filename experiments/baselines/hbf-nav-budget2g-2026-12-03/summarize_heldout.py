"""Aggregate completed remote-only held-out serving runs; no model/measurement mixing."""
import argparse
import csv
import hashlib
import json
import socket
import statistics
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert socket.gethostname().split('.')[0] in {'cloudsys01', 'cloudsys02'}, 'Remote execution only'
    p = argparse.ArgumentParser()
    p.add_argument('--summary', action='append', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=False)
    rows = []
    sources = {}
    identities = set()
    for name in args.summary:
        path = Path(name).resolve()
        run = json.loads(path.read_text())
        assert run['complete'] and run['queries'] == [4608, 8704]
        assert run['config']['mode'] == 'test' and run['config']['reps'] == 3
        assert len(run['quality']) == 3
        config = run['frozen_configuration']
        identities.add(tuple(config[k] for k in ['K', 'R', 'L', 'width', 'feed', 'algo', 'graph_manifest_sha256', 'pq_manifest_sha256', 'placement_sha256']))
        sources[str(path)] = digest(path)
        quality = {q['rep']: q['recall'] for q in run['quality']}
        for rep in range(3):
            records = [r for r in run['records'] if r['rep'] == rep]
            assert len(records) == 32 and sorted(r['query'] for r in records) == list(range(4608, 8704, 128))
            durations = [r['service_wall_ns'] / 1e6 for r in records]
            memory = [r['memory'] for r in records]
            assert max(m['shared_device_peak'] for m in memory) <= 1984 * 2**20
            assert max(m['physical_sample_delta_from_initial_context'] for m in memory) <= 2 * 2**30
            assert max(m['shared_pinned_host_peak'] for m in memory) <= 16 * 2**30
            row = dict(arm=config['arm'], rep=rep, recall=quality[rep], quality_pass=quality[rep] >= .96,
                       sum_batch_service_ms=sum(durations), median_batch_service_ms=statistics.median(durations),
                       max_batch_service_ms=max(durations), device_ledger_peak_bytes=max(m['shared_device_peak'] for m in memory),
                       sampled_physical_delta_peak_bytes=max(m['physical_sample_delta_from_initial_context'] for m in memory),
                       pinned_host_peak_bytes=max(m['shared_pinned_host_peak'] for m in memory))
            for key in sorted(set().union(*(r['traffic'].keys() for r in records))):
                row['sum_batch_' + key] = sum(r['traffic'].get(key, 0) for r in records)
            rows.append(row)
    assert len(identities) == 1, 'Within-index allocation comparison changed search/index/placement-training identity'
    assert len({r['arm'] for r in rows}) * 3 == len(rows), 'Duplicate arm/rep inputs'
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with (out / 'per_rep.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = dict(complete=True, sources=sources, per_rep=rows, script_sha256=digest(__file__),
                  all_quality_pass=all(r['quality_pass'] for r in rows),
                  scope='Measured A6000 CPU-memory/PCIe B128 service; sum of32 batch services, not uninterrupted4096-query wall or HBF latency',
                  limitations=['Distinct raw-page counts are per-batch distinct sums, not corpus-global unique pages',
                               'Memory samples do not certify every instantaneous untracked allocation',
                               'No navigation cold-page or sense count is inferred from terminal candidates',
                               'No separate-run subtraction is used to infer pure navigation compute or exposed waiting'])
    (out / 'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(complete=True, arms=len(rows)//3, all_quality_pass=report['all_quality_pass'], out=str(out))))


if __name__ == '__main__':
    main()
