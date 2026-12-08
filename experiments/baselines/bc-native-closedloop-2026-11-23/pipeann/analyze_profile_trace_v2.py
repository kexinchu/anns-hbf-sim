#!/usr/bin/env python3
"""Audit native PipeANN per-query counters/events without replaying or running search.

Events: [query_timer_us, kind, node_id, parent_id, discovery_depth, offset, bytes]
Kinds: 0 seed, 1 first discovery, 2 pre-reader issue marker, 3 host-observed
completion, 4 expansion. These are not device timestamps or a complete DAG.
"""
import argparse, collections, csv, hashlib, json, math
from pathlib import Path
NULL_PARENT = 2**32 - 1

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def distribution(values):
    if not values:
        return dict(count=0, min=None, mean=None, p50=None, p90=None, p95=None, p99=None, max=None)
    v = sorted(values)
    def q(frac):
        pos = frac * (len(v)-1); lo = int(pos); hi = min(lo+1, len(v)-1)
        return v[lo] + (pos-lo)*(v[hi]-v[lo])
    return dict(count=len(v), min=v[0], mean=sum(v)/len(v), p50=q(.5), p90=q(.9),
                p95=q(.95), p99=q(.99), max=v[-1])

def analyze_row(row, meta, page_size, guard_verified):
    require(meta.get('mode') in (0, 2), 'only audited beam mode0 and pipe mode2 are supported')
    qid = row['query_row']; prefix = f'query_row={qid}: '
    def check(ok, why): require(ok, prefix+why)
    nr = int(row['request_count']); nb = int(row['requested_bytes'])
    nc = int(row['completed_observed']); cb = int(row['completed_bytes'])
    check(nr >= 0 and nb >= 0 and nr == nc and nb == cb, 'native request/completion counters disagree')
    check(nb % page_size == 0, 'native byte count not page aligned')
    check(len(row['ids']) == len(row['distances']) and len(set(row['ids'])) == len(row['ids']), 'invalid result shape or duplicate IDs')
    check(all(isinstance(x, int) and x >= 0 for x in row['ids']), 'invalid output node ID')
    wrapper = row['end_us'] - row['begin_us']; native = row['native_us']
    check(wrapper >= 0 and native >= 0, 'negative duration')
    if meta.get('mode') == 2:
        check(row['native_ios'] == nb/page_size, 'pipe native_ios != accounted page units')
    elif meta.get('mode') == 0:
        check(row['native_ios'] == nr, 'beam native_ios != accounted requests')
        check(row['expanded_nodes'] == nr, 'beam expanded-node count != completed frontier requests')
        check((nr == 0 and row['native_hops'] == 0) or (nr > 0 and 0 < row['native_hops'] <= nr), 'invalid beam blocking-batch count')
    result = dict(query_row=qid, output_ids=row['ids'], wrapper_us=wrapper, native_us=native,
        request_count=nr, submitted_bytes_native_accounted=nb,
        host_observed_completion_count=nc, completed_bytes_native_accounted=cb,
        actual_submitted_bytes_verified=nb if guard_verified else None,
        successful_completed_bytes_verified=cb if guard_verified else None,
        completion_length_guard_verified=guard_verified,
        expanded_nodes_native=row['expanded_nodes'], max_inflight_native=row['max_inflight'],
        native_io_batches_with_explicit_barrier=row['native_hops'] if meta['mode']==0 else None,
        completion_observation_semantics='after_whole_frontier_read_barrier' if meta['mode']==0 else 'native_fifo_ready_queue_consumption',
        trace_status='untraced', traced_event_count=0,
        unique_pages=None, repeated_page_references=None, repeated_page_bytes=None,
        identical_interval_reissues=None, issued_not_expanded_count=None,
        issued_not_expanded_bytes=None, issued_not_expanded_node_ids=None,
        inflight_host_observed=None, discovery_parent_depth=None,
        issue_to_host_observed_completion_us=None)
    events = row.get('events', [])
    if not events:
        check(not (qid < meta.get('trace_limit', 0) and nr > 0), 'metadata promised events but row is untraced')
        return result, []
    check(qid < meta.get('trace_limit', meta['queries']), 'events exceed declared trace coverage')
    births = {}; requests = {}; pending = set(); completed = set(); expansions = {}
    seen_pages = set(); intervals = collections.Counter(); max_depth = 0
    peak = 0; area = 0; last_us = 0; n_page_refs = 0; overlap_requests = 0
    for ordinal, event in enumerate(events):
        check(len(event) == 7 and all(isinstance(v, int) for v in event), 'malformed event')
        us, kind, node, parent, depth, offset, length = event
        check(us >= last_us and node >= 0 and depth >= 0, 'non-monotonic time or invalid ID/depth')
        area += len(pending)*(us-last_us); last_us = us
        if kind in (0, 1):
            check(node not in births, 'duplicate first-discovery event')
            if kind == 0:
                check(parent == NULL_PARENT and depth == 0, 'invalid seed')
            else:
                check(parent in expansions and depth == births[parent]['depth']+1, 'discovery parent was not expanded')
            check(offset == 0 and length == 0, 'discovery has unexpected IO range')
            births[node] = dict(parent_id=parent, depth=depth, discovered_us=us)
            max_depth = max(max_depth, depth)
            continue
        check(node in births, 'event before first discovery')
        check((parent, depth) == (births[node]['parent_id'], births[node]['depth']), 'event parent/depth changed')
        if kind == 2:
            check(node not in requests and length > 0 and offset >= 0 and offset % page_size == 0 and length % page_size == 0,
                  'duplicate node issue or unaligned IO')
            pages = list(range(offset//page_size, (offset+length)//page_size))
            overlap = sum(p in seen_pages for p in pages)
            overlap_requests += int(overlap > 0)
            n_page_refs += len(pages); seen_pages.update(pages); intervals[(offset, length)] += 1
            requests[node] = dict(query_row=qid, issue_ordinal=len(requests), node_id=node,
                parent_id=parent, discovery_depth=depth, discovered_us=births[node]['discovered_us'],
                offset=offset, bytes=length, page_indices=pages, previously_read_page_references=overlap,
                issue_marker_us=us, host_observed_completion_us=None, issue_to_host_observed_completion_us=None,
                expanded=False, expansion_us=None, returned_in_topk=node in row['ids'])
            pending.add(node); peak = max(peak, len(pending))
        elif kind == 3:
            check(node in pending, 'completion without one pending issue')
            request = requests[node]
            check((offset, length) == (request['offset'], request['bytes']), 'completion range differs from issue')
            request['host_observed_completion_us'] = us
            request['issue_to_host_observed_completion_us'] = us-request['issue_marker_us']
            pending.remove(node); completed.add(node)
        elif kind == 4:
            check(node in completed and node not in expansions, 'expansion without completion or duplicate expansion')
            check(offset == 0 and length == 0, 'expansion has unexpected IO range')
            expansions[node] = us; requests[node]['expanded'] = True; requests[node]['expansion_us'] = us
        else:
            raise ValueError(prefix+f'unknown event kind {kind}')
    check(not pending, 'trace ended with pending reads; not a complete per-query trace')
    check(len(requests) == nr and len(completed) == nc, 'event request/completion counts disagree with native counters')
    check(sum(r['bytes'] for r in requests.values()) == nb == cb, 'event byte counts disagree with native counters')
    check(len(expansions) == row['expanded_nodes'], 'expanded-node count mismatch')
    check(peak == row['max_inflight'], 'max host-observed inflight mismatch')
    check(set(row['ids']) <= set(expansions), 'returned result was not expanded in this native trace format')
    check(last_us <= native+1 and last_us <= wrapper+1, 'event clock extends beyond native/wrapper duration')
    reqs = list(requests.values())
    latency_sum = sum(r['issue_to_host_observed_completion_us'] for r in reqs)
    check(area == latency_sum, 'inflight area != sum per-request host-observed latency')
    first_issue = min((r['issue_marker_us'] for r in reqs), default=None)
    last_completion = max((r['host_observed_completion_us'] for r in reqs), default=None)
    active = (last_completion-first_issue) if reqs else 0
    not_expanded = [r for r in reqs if not r['expanded']]
    result.update(trace_status='complete_query_events', traced_event_count=len(events),
        unique_pages=len(seen_pages), page_reference_count=n_page_refs,
        repeated_page_references=n_page_refs-len(seen_pages), repeated_page_bytes=(n_page_refs-len(seen_pages))*page_size,
        unique_request_intervals=len(intervals), identical_interval_reissues=sum(v-1 for v in intervals.values()),
        requests_overlapping_previously_read_pages=overlap_requests,
        issued_not_expanded_count=len(not_expanded), issued_not_expanded_bytes=sum(r['bytes'] for r in not_expanded),
        issued_not_expanded_node_ids=[r['node_id'] for r in not_expanded],
        inflight_host_observed=dict(max=peak, area_requests_us=area,
            time_weighted_mean_over_native_call=area/native if native else None,
            time_weighted_mean_over_wrapper_call=area/wrapper if wrapper else None,
            time_weighted_mean_over_first_issue_to_last_observed_completion=area/active if active else None,
            first_issue_marker_us=first_issue, last_host_observed_completion_us=last_completion,
            active_io_window_us=active),
        discovery_parent_depth=dict(seed_count=sum(x['parent_id']==NULL_PARENT for x in births.values()),
            discovered_nodes=len(births), max_discovered=max_depth,
            issued=distribution([r['discovery_depth'] for r in reqs]),
            expanded=distribution([births[node]['depth'] for node in expansions])),
        issue_to_host_observed_completion_us=distribution([r['issue_to_host_observed_completion_us'] for r in reqs]))
    return result, reqs

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--meta', type=Path)
    p.add_argument('--configuration', type=Path)
    p.add_argument('--guard-manifest', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--page-size', type=int, default=4096)
    p.add_argument('--require-complete-events', action='store_true')
    a = p.parse_args()
    require(not a.output.exists(), 'output directory already exists; choose a fresh result path')
    meta_path = a.meta or a.input.with_suffix('.meta.json')
    meta = json.loads(meta_path.read_text())
    require(meta.get('core_counters_enabled') is True, 'requires instrumented core; zero timing counters are not measurements')
    require(a.page_size == 4096, 'this frozen native trace contract uses 4096-byte host pages')
    cfg_path = a.configuration or a.input.parent/'configuration.json'
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    guards = json.loads(a.guard_manifest.read_text()) if a.guard_manifest else {}
    allowed_hashes = {v.get('sha256') for v in guards.values() if isinstance(v, dict) and v.get('reader_sha256')}
    binary_hash = cfg.get('binary_sha256')
    guard_verified = bool(binary_hash and binary_hash in allowed_hashes)
    rows = [json.loads(l) for l in a.input.read_text().splitlines() if l.strip()]
    require(len(rows) == meta['queries'], 'row count differs from metadata')
    require([r['query_row'] for r in rows] == list(range(len(rows))), 'query rows must be complete and ordered')
    analyzed = []; requests = []
    for row in rows:
        result, reqs = analyze_row(row, meta, a.page_size, guard_verified)
        analyzed.append(result); requests.extend(reqs)
    traced = sum(r['trace_status']=='complete_query_events' for r in analyzed)
    if a.require_complete_events:
        require(traced == len(rows), f'only {traced}/{len(rows)} queries have complete events')
    summary = dict(schema='pipeann-profile-audit-v2', input=str(a.input.resolve()), input_sha256=sha(a.input),
        metadata=str(meta_path.resolve()), metadata_sha256=sha(meta_path), metadata_values=meta,
        configuration=str(cfg_path.resolve()) if cfg_path.exists() else None,
        configuration_sha256=sha(cfg_path) if cfg_path.exists() else None,
        guard_manifest_sha256=sha(a.guard_manifest) if a.guard_manifest else None,
        binary_sha256=binary_hash, completion_length_guard_verified=guard_verified,
        queries=len(rows), queries_with_complete_events=traced, queries_without_events=len(rows)-traced,
        totals_all_queries=dict(request_count=sum(r['request_count'] for r in analyzed),
            submitted_bytes_native_accounted=sum(r['submitted_bytes_native_accounted'] for r in analyzed),
            completed_bytes_native_accounted=sum(r['completed_bytes_native_accounted'] for r in analyzed)),
        totals_traced_queries=dict(requests=len(requests), unique_pages_across_traced_queries=len({page for r in requests for page in r['page_indices']}),
            issued_not_expanded=sum(not r['expanded'] for r in requests)),
        limitations=[
            'query_row identifies the selected input row, not an original query ID unless separately mapped.',
            'Issue markers precede reader submission; mode2 completions mark FIFO host observation; mode0 completions are emitted after the entire frontier read barrier. Neither is actual device/CQE arrival time.',
            'Mode0 native_hops counts nonempty blocking I/O batches; mode2 has no comparable explicit-barrier count. Do not compare either with full-DAG dependency depth.',
            'Inflight integrates issue-marker to host-observed completion; it is not hardware queue occupancy.',
            'Discovery-parent chains contain first-discovery information edges, not all ranking/control/GPU dependencies or a complete DAG; no global rounds are inferred.',
            'A node request not expanded can still carry useful page data or influence ranking; its bytes are not automatically avoidable waste.',
            'Repeated pages are host 4KiB offset overlaps, not NAND senses or HBF bank events.',
            'Legacy unguarded traces retain accounted bytes but verified actual/completed-byte fields are null; metadata alone cannot validate CQE lengths.',
            'Event-derived metrics cover only traced queries; untraced queries retain null event metrics, never estimates.',
            'Detailed tracing perturbs timing. Diagnostics are not uninstrumented throughput results.'
        ])
    if guard_verified:
        summary['totals_all_queries']['actual_submitted_bytes_verified'] = sum(r['actual_submitted_bytes_verified'] for r in analyzed)
        summary['totals_all_queries']['successful_completed_bytes_verified'] = sum(r['successful_completed_bytes_verified'] for r in analyzed)
    a.output.mkdir(parents=True)
    (a.output/'per_query.jsonl').write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in analyzed))
    (a.output/'requests.jsonl').write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in requests))
    (a.output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(queries=len(rows), traced_queries=traced, traced_requests=len(requests),
        all_query_bytes=summary['totals_all_queries'], completion_length_guard_verified=guard_verified,
        output=str(a.output)), indent=2))

if __name__ == '__main__':
    main()
