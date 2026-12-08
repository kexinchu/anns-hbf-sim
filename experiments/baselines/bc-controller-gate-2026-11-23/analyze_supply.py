#!/usr/bin/env python3
"""Offline host-wave accounting. No HBF mapping, simulation, or speedup estimate."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'bc-native-closedloop-2026-11-23'
ANALYSIS = BASE / 'final-analysis-v1/pagesearch'
RAW = BASE / 'evidence/final-native-results-v1/final-v1-profiles'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def envelope(waves):
    # Every miss counted from start of submission until batch wait returns.
    # Some are not submitted yet or already complete: an upper envelope,
    # NOT the actual hardware queue, ready list, or service concurrency.
    events = defaultdict(lambda: [0, 0])
    for w in waves:
        n = w['actual_miss_pages']
        if n:
            events[w['submit_begin_ns']][0] += n
            events[w['wait_end_ns']][0] -= n
            events[w['submit_begin_ns']][1] += 1
            events[w['wait_end_ns']][1] -= 1
    start = min(w['submit_begin_ns'] for w in waves)
    end = max(w['wait_end_ns'] for w in waves)
    events[start]; events[end]
    last, pages, batches = start, 0, 0
    histogram = Counter()
    max_batches = 0
    for t, (dp, db) in sorted(events.items()):
        histogram[pages] += t-last
        pages += dp; batches += db
        assert pages >= 0 and 0 <= batches <= 8
        max_batches = max(max_batches, batches)
        last = t
    assert pages == batches == 0 and sum(histogram.values()) == end-start
    occupied = sum(ns for n, ns in histogram.items() if n)
    return dict(observed_window_ns=end-start,
        max_pages=max(n for n, ns in histogram.items() if ns),
        mean_pages_including_gaps=sum(n*ns for n, ns in histogram.items())/(end-start),
        mean_pages_when_envelope_nonempty=sum(n*ns for n, ns in histogram.items())/occupied,
        max_simultaneous_miss_batches=max_batches,
        nonempty_fraction=occupied/(end-start),
        histogram_ns=dict(sorted(histogram.items())))

def main():
    output = HERE / 'supply.json'
    if output.exists():
        raise SystemExit('Refuse overwrite; preserve previous derived output.')
    cases = json.loads((ANALYSIS/'T8_512_CELLS.json').read_text())
    rows = []
    for case in cases:
        key = case['key']; profile = case['results']['profile']
        wavefile = ANALYSIS/key/'per_wave.csv'
        waves = [{k:int(v) for k,v in w.items()} for w in csv.DictReader(wavefile.open())]
        trace = RAW/('profile-'+key)/f"timeline_L{profile['config']['L']}.csv"
        assert sha(trace) == profile['source_hashes'][trace.name]
        groups = defaultdict(list)
        for row in csv.DictReader(trace.open()):
            groups[int(row['query_local_id']), int(row['io_wave'])].append(row)
        assert len(groups) == len(waves)
        for w in waves:
            raw = groups[w['query_local_id'], w['io_wave']]
            assert len(raw) == w['logical_pages']
            assert all(int(r[k]) == w[k] for r in raw for k in
                       ['submit_begin_ns', 'submit_end_ns', 'compute_end_ns', 'wait_end_ns'])
        miss = [w for w in waves if w['actual_miss_pages']]
        total = sum(w['actual_miss_pages'] for w in waves)
        assert total*4096 == profile['actual_submitted_bytes_mean']*32
        wait = sum(w['miss_wait_interval_ns'] for w in waves)
        buckets = []
        for lo,hi in [(1,1),(2,2),(3,4),(5,8),(9,16),(17,32)]:
            bucket = [w for w in miss if lo <= w['actual_miss_pages'] <= hi]
            buckets.append(dict(lo=lo,hi=hi,waves=len(bucket),
                miss_pages=sum(w['actual_miss_pages'] for w in bucket),
                host_wait_ns=sum(w['miss_wait_interval_ns'] for w in bucket),
                fraction_of_miss_wait=sum(w['miss_wait_interval_ns'] for w in bucket)/wait))
        assert sum(b['waves'] for b in buckets) == len(miss)
        assert sum(b['host_wait_ns'] for b in buckets) == wait
        timing = case['results']['test1024_five_blocks']
        rows.append(dict(family=case['cell']['family'],target=case['cell']['target'],key=key,
            queries=32,logical_waves=len(waves),miss_waves=len(miss),miss_pages=total,
            miss_pages_per_nonempty_wave=total/len(miss),
            max_miss_pages_per_wave=max(w['actual_miss_pages'] for w in waves),
            buckets=buckets,host_envelope=envelope(waves),
            full1024_miss_pages_per_nonempty_wave=
                timing['actual_submitted_bytes']['mean']/4096/timing['physical_miss_waves']['mean'],
            trace_sha256=sha(trace),derived_wave_sha256=sha(wavefile)))
    report = dict(scope='Four separate native 32-query CPU/NVMe profiles. No mixing of clocks or profiles. Host batch upper envelopes include unsubmitted/already-completed pages. Not actual outstanding requests, ready requests, HBF concurrency, resource utilization, a semantic DAG, or a performance bound. Full1024 ratios use corresponding native counts only.',
        script_sha256=sha(Path(__file__)),input_sha256=sha(ANALYSIS/'T8_512_CELLS.json'),rows=rows)
    output.write_text(json.dumps(report,indent=2)+'\n')
    for r in rows:
        print(r['family'],r['target'],'miss/wave',round(r['miss_pages_per_nonempty_wave'],3),
              'envelope max/mean',r['host_envelope']['max_pages'],
              round(r['host_envelope']['mean_pages_including_gaps'],3),
              'small-wave wait',round(sum(b['fraction_of_miss_wait'] for b in r['buckets'] if b['hi']<=2),4))

if __name__ == '__main__':
    main()
