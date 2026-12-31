"""Recompute local cost of publishing an OCP prefix from matched CUDA trials."""
import argparse
import csv
from pathlib import Path
from statistics import mean, median


def batches(raw, label):
    with (raw / 'timing.csv').open() as f:
        samples = list(csv.DictReader(f))
    rows = {(int(s['batch']), int(s['trial']), int(s['grain'])): s for s in samples}
    if len(rows) != len(samples):
        raise ValueError('duplicate timing trial')
    result = []
    for batch in range(32):
        whole = [rows[batch, t, 0] for t in range(7)]
        part = [rows[batch, t, 262144] for t in range(7)]
        def times(records, key):
            return [float(r[key]) for r in records]
        def difference(a, b, key):
            return median(x-y for x,y in zip(times(a,key),times(b,key),strict=True))
        result.append(dict(collection=label,batch=batch,
                           whole_first_us=median(times(whole,'first_us')),
                           segment_first_us=median(times(part,'first_us')),
                           paired_first_lead_us=difference(whole,part,'first_us'),
                           whole_total_us=median(times(whole,'production_event_us')),
                           segment_total_us=median(times(part,'production_event_us')),
                           paired_extra_work_us=difference(part,whole,'production_event_us')))
    return result


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('confirm', type=Path)
    parser.add_argument('out', type=Path)
    a = parser.parse_args()
    groups = [batches(a.first,'first'),batches(a.confirm,'confirm')]
    write(a.out/'cuda_batches.csv', groups[0] + groups[1])
    fields = [k for k in groups[0][0] if k.endswith('_us')]
    summary = []
    for group in groups:
        for rep, selected in [('0',group[:16]),('1',group[16:]),('both',group)]:
            summary.append(dict(collection=group[0]['collection'],rep=rep,
                                **{f:mean(r[f] for r in selected) for f in fields}))
    write(a.out/'cuda_summary.csv', summary)
