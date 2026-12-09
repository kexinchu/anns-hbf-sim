"""Analyze complete CUPTI activities; run on the remote experimental host.

Interval unions/intersections measure concurrency, never achieved utilization.
Host markers must bracket an explicitly synchronized endpoint. No CUDA context.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def category(record):
    if record['type'] == 'kernel':
        return 'kernel'
    # CUpti_ActivityMemcpyKind from CUDA 12.4 installed cupti_activity.h.
    return {1: 'h2d', 2: 'd2h', 8: 'd2d'}.get(record['copy_kind'], 'other_copy')


def interval_union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def intersection_duration(left, right):
    left, right = interval_union(left), interval_union(right)
    i = j = total = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def sweep(records, start, end):
    events = collections.defaultdict(list)
    summed = collections.Counter()
    stream_counts = collections.Counter()
    bytes_by_kind = collections.Counter()
    for r in records:
        a, b = max(start, r['start_ns']), min(end, r['end_ns'])
        if b <= a:
            continue
        kind = category(r)
        stream = (r['device'], r['context'], r['stream'])
        summed[kind] += b - a
        stream_counts[str(stream)] += 1
        if r['type'] == 'memcpy':
            # Complete bytes only; partial interval does not imply partial bytes.
            if a == r['start_ns'] and b == r['end_ns']:
                bytes_by_kind[kind] += r['bytes']
        events[a].append((kind, stream, 1))
        events[b].append((kind, stream, -1))
    active = collections.Counter()
    kernel_streams = collections.Counter()
    duration = collections.Counter()
    last = start
    for timestamp in sorted(set(events) | {start, end}):
        dt = timestamp - last
        k, h, d = active['kernel'] > 0, active['h2d'] > 0, active['d2h'] > 0
        copy = any(active[x] > 0 for x in ('h2d', 'd2h', 'd2d', 'other_copy'))
        any_activity = k or copy
        flags = {
            'kernel_union': k, 'h2d_union': h, 'd2h_union': d,
            'all_copy_union': copy, 'all_activity_union': any_activity,
            'kernel_h2d_overlap': k and h, 'kernel_d2h_overlap': k and d,
            'kernel_any_copy_overlap': k and copy,
            'kernel_multistream_overlap': sum(v > 0 for v in kernel_streams.values()) >= 2,
            'no_recorded_kernel_or_copy': not any_activity,
        }
        for label, yes in flags.items():
            if yes:
                duration[label] += dt
        for kind, stream, change in events[timestamp]:
            active[kind] += change
            assert active[kind] >= 0
            if kind == 'kernel':
                kernel_streams[stream] += change
                assert kernel_streams[stream] >= 0
        last = timestamp
    assert all(v == 0 for v in active.values())
    assert duration['all_activity_union'] + duration['no_recorded_kernel_or_copy'] == end - start
    return dict(interval_ms={k: v / 1e6 for k, v in duration.items()},
                activity_duration_sum_ms={k: v / 1e6 for k, v in summed.items()},
                fully_contained_copy_bytes=dict(bytes_by_kind), records_by_stream=dict(stream_counts))


def analyze(path):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    summaries = [r for r in rows if r['type'] == 'summary']
    assert len(summaries) == 1 and summaries[0]['complete'], 'Incomplete CUPTI capture'
    for key in ('dropped_records', 'invalid_timestamps', 'errors'):
        assert summaries[0][key] == 0, (key, summaries[0])
    records = [r for r in rows if r['type'] in ('kernel', 'memcpy')]
    assert records and all(0 < r['start_ns'] <= r['end_ns'] for r in records)
    assert sum(r['type'] == 'kernel' for r in records) == summaries[0]['kernel_records']
    assert sum(r['type'] == 'memcpy' for r in records) == summaries[0]['memcpy_records']
    assert len({r['device'] for r in records}) == 1, 'This analysis expects a single GPU'
    markers = {r['label']: r['timestamp_ns'] for r in rows if r['type'] == 'host_marker'}
    assert len([r for r in rows if r['type'] == 'host_marker']) == len(markers), 'Duplicate markers'
    if 'endpoint_start' in markers and 'endpoint_end' in markers:
        start, end = markers['endpoint_start'], markers['endpoint_end']
        scope = 'host markers around synchronized endpoint'
    else:
        start, end = min(r['start_ns'] for r in records), max(r['end_ns'] for r in records)
        scope = 'first activity start to last activity end; NOT host endpoint'
    assert end > start
    result = sweep(records, start, end)
    result.update(source=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  span_ms=(end - start) / 1e6, scope=scope, metadata=rows[0],
                  complete_summary=summaries[0], markers=markers,
                  outside_or_partial_records=sum(r['start_ns'] < start or r['end_ns'] > end for r in records),
                  limitation='Instrumented activity concurrency; gaps may contain CPU work, event waits, memset or unrecorded operations. Not SM/DRAM utilization; not ordinary throughput.')
    by_name = collections.defaultdict(lambda: dict(count=0, summed_ms=0.0))
    for r in records:
        if r['type'] == 'kernel':
            a, b = max(start, r['start_ns']), min(end, r['end_ns'])
            if b <= a:
                continue
            entry = by_name[r.get('demangled', r['name'])]
            entry['count'] += 1
            entry['summed_ms'] += (b - a) / 1e6
    result['kernels'] = dict(by_name)
    staging = []
    for label, timestamp in markers.items():
        if label.startswith('host_staging_begin '):
            suffix = label[len('host_staging_begin '):]
            finish = markers.get('host_staging_end ' + suffix)
            assert finish is not None and finish >= timestamp, ('unpaired host staging marker', label)
            a, b = max(start, timestamp), min(end, finish)
            if b > a:
                staging.append((a, b))
    staging.sort()
    assert all(b <= c for (_, b), (c, _) in zip(staging, staging[1:])), 'Expected single submitting host thread'
    if staging:
        result['host_staging'] = dict(
            observed_chunks=len(staging), marker_duration_sum_ms=sum(b - a for a, b in staging) / 1e6,
            scope='Explicit host-staging markers, instrumented; may overlap GPU activity and must not be added to device duration sums.')
        for kind in ('h2d', 'kernel'):
            device_intervals = [(max(start, r['start_ns']), min(end, r['end_ns']))
                                for r in records if category(r) == kind]
            result['host_staging']['overlap_' + kind + '_ms'] = intersection_duration(staging, device_intervals) / 1e6
    return result


def selftest():
    def r(kind, a, b, stream=1):
        return dict(type='kernel' if kind == 'k' else 'memcpy', start_ns=a, end_ns=b,
                    device=0, context=1, stream=stream, copy_kind=1, bytes=10)
    d = sweep([r('k', 10, 50), r('k', 20, 30, 2), r('h', 0, 25, 3)], 0, 100)
    expected = {'kernel_union': 40, 'h2d_union': 25, 'all_activity_union': 50,
                'kernel_h2d_overlap': 15, 'kernel_multistream_overlap': 10,
                'no_recorded_kernel_or_copy': 50}
    for k, v in expected.items():
        assert abs(d['interval_ms'][k] - v / 1e6) < 1e-15, (k, d)
    # Adjacent intervals have no overlap; clipping and equal timestamp order are safe.
    d = sweep([r('k', 0, 20), r('h', 20, 40)], 10, 30)
    assert d['interval_ms'].get('kernel_h2d_overlap', 0) == 0
    assert abs(d['interval_ms']['all_activity_union'] - 20 / 1e6) < 1e-15
    assert d['fully_contained_copy_bytes'] == {}
    assert intersection_duration([(0, 20), (10, 30)], [(15, 25), (20, 40)]) == 15
    assert intersection_duration([(0, 20)], [(20, 40)]) == 0
    print('interval_selftest_passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('traces', nargs='*', type=Path)
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        selftest()
    for path in args.traces:
        result = analyze(path)
        target = path.with_suffix('.overlap.json')
        target.write_text(json.dumps(result, indent=2))
        print(json.dumps({k: result[k] for k in ('source', 'span_ms', 'scope', 'interval_ms')}))
