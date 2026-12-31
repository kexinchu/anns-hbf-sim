"""Optional LAION byte-closure test requiring CUDA/CuPy and the archived native IVF library."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
from collections import Counter
import sys
from unittest.mock import patch

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/laion-ivf-rabitq'))
from graph_hbf_ab import Endpoint, Media, PHYSICAL_SENSE_FIELDS


QUERY_SEQUENCE = (0, 1, 0, 1)
PROFILES = {'two_die_off': (2, 0, False), 'two_die_disturb': (2, 12, False),
            'upper_power_retention': (2, 0, True), 'eight_high_shared_link': (8, 2, False)}
SINGLE_STACK = 'ocp_single_stack_eight_layers'
PROFILES[SINGLE_STACK] = (4, 10, False)
AUDITS = ('physical_no_trigger', 'physical_trigger', 'physical_headroom')
THERMAL_IO = ('io_disabled', 'io_normal', 'io_light')
PROFILES.update({name: (2, 0, False) for name in AUDITS + THERMAL_IO})
IO_GAP = 40_000_000
IO_TIMEOUT = 2_000_000_000
ITERATIONS = 24
PROBES = 40


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class CheckedEndpoint(Endpoint):
    def gather(self, ids, media):
        if self.arm == 'graph-exact':
            # The frontier kernel already copied its child IDs to the host. Read
            # the associated beam keys (with expanded flags) before their merge.
            # Verification transfer is outside all modeled/timed CUDA intervals.
            self.graph_trace.append((tuple(sorted(map(int, ids[ids >= 0]))),
                                     tuple(map(int, self.keys.get()[0]))))
        return super().gather(ids, media)


class ResidentMedia(Media):
    def wait(self, ps):
        self.cuda_gaps.append(ps)


class VerifiedMedia(Media):
    """Check every HBF return before the endpoint copies it to device memory."""

    def fetch(self, pages):
        assert np.all(pages >= 0), 'GPU requested a page outside the reference closure'
        # Canonicalize only the controller issue order in the paired audit. CUDA
        # gather maps each returned payload back to its original frontier slot.
        if self.audit:
            pages = np.sort(pages)
        wait = super().fetch(pages)
        for page in pages:
            assert digest(self.payload_pages[page]) == self.digests[page]
        return wait

    def wait(self, ps):
        if self.audit:
            ps = next(self.cuda_gaps)
        super().wait(ps)



def audit_trace(path, dies, threshold, expected, stats, keep_gate_events=False, single_stack=False):
    # Recompute the ledger at physical (channel,die,bank,block) granularity,
    # independent of the server's counters, logical generation and reported peak.
    counts = dict.fromkeys(PHYSICAL_SENSE_FIELDS, 0)
    epochs, migrating = {}, set()
    programs = erases = commits = 0
    evidence = path.with_suffix('.events.gz')
    layer_issues = [Counter() for _ in range(2*dies)]
    last_end, transfers, link_wait_ps = {}, Counter(), Counter()
    issue_events = {b'sense-issue':'senses', b'program-issue':'programs', b'erase-issue':'erases'}
    with path.open('rb') as src, gzip.open(evidence, 'wb', compresslevel=1) as kept:
        for line in src:
            if single_stack and line.startswith((b'NAND sense-issue ', b'NAND program-issue ', b'NAND erase-issue ')):
                _, action, _, _, ch, die, _, _, _ = line.split()
                # Independent wiring assumption: alternating channels vertically.
                layer = 2*int(die) + int(ch)
                layer_issues[layer][issue_events[action]] += 1
                if action != b'sense-issue':
                    kept.write(line)
            if single_stack and line.startswith(b'CORE '):
                kept.write(line)
                _, ch, link, arrival, start, end = line.split()
                ch, link, arrival, start, end = map(int, (ch, link, arrival, start, end))
                assert ch in (0,1) and link == 0 and start == max(arrival,last_end.get(ch,0))
                assert end > start
                last_end[ch] = end
                transfers[ch] += 1
                link_wait_ps[ch] += start-arrival
            if keep_gate_events and line.startswith((b'IO-ADMIT ', b'THERM-MODE ', b'FG-ISSUE ', b'FG-COMPLETE ')):
                kept.write(line)
            elif line.startswith((b'START ', b'COMMIT ')):
                kept.write(line)
                tag, logical, _, _ = line.split()
                first = int(logical)
                lane = (first % 2, first // 32 % dies)
                if tag == b'START':
                    assert lane not in migrating
                    migrating.add(lane)
                else:
                    migrating.remove(lane)
                    commits += 1
            elif line.startswith((b'NAND sense-issue ', b'NAND erase-finish ', b'NAND program-finish ')):
                kept.write(line)
                _, event, _, _, ch, die, bank, block, _ = line.split()
                address = tuple(map(int, (ch, die, bank, block)))
                if event == b'erase-finish':
                    erases += 1
                    epochs.pop(address, None)
                elif event == b'program-finish':
                    programs += 1
                else:
                    count = epochs[address] = epochs.get(address, 0) + 1
                    counts['total_senses'] += 1
                    counts['copy_senses' if address[:2] in migrating else 'demand_senses'] += 1
                    counts['peak_per_erase_epoch'] = max(counts['peak_per_erase_epoch'], count)
                    if threshold:
                        counts['epochs_reaching_x'] += count == threshold
                        counts['epochs_exceeding_x'] += count == threshold + 1
                        counts['senses_above_x'] += count > threshold
    assert not migrating and counts == expected, (counts, expected)
    assert commits == stats['refreshes'] and erases == stats['copy_erases'] and programs == stats['copy_programs']
    if single_stack:
        assert set(transfers) == {0,1}
        for layer, observed in enumerate(layer_issues):
            assert all(observed[k] == stats['thermal_layers'][layer][k] > 0 for k in issue_events.values())
        stats['single_stack_trace'] = dict(channel_major_lane_layers=[2*d+c for c in range(2) for d in range(dies)],
                                           by_layer=layer_issues, core_transfers=dict(transfers),
                                           core_wait_ps_by_channel=dict(link_wait_ps))
    path.unlink()
    return dict(file=evidence.name, sha256=file_digest(evidence), commits=commits,
                program_finishes=programs, erase_finishes=erases, **counts)


def audit_gate(path, name, stats, requests):
    waits = {'FG': [], 'COPY': []}
    modes, ids, ticks = set(), set(), []
    with path.open('rb') as events:
        for row in events:
            if row.startswith(b'IO-ADMIT '):
                _, tick, group, rid, size, mode, delay = row.split()
                assert rid not in ids and int(size) == 4096
                ids.add(rid)
                modes.add(mode.decode())
                ticks.append(int(tick))
                waits[group.decode()].append(int(delay))
    if name == 'io_disabled':
        assert not ids and 'thermal_io' not in stats
        return dict(enabled=False)
    mode = 'Light' if name == 'io_light' else 'Normal'
    gate = stats['thermal_io']
    assert modes == {mode} and gate['mode'] == mode
    assert gate['pending'] == gate['live_trip'] == gate['latched_trip'] == 0
    assert len(waits['FG']) == gate['foreground'] == requests
    assert len(waits['COPY']) == gate['copies'] == stats['copy_reads'] + stats['copy_programs']
    all_waits = waits['FG'] + waits['COPY']
    assert (sum(w > 0 for w in all_waits), sum(all_waits), max(all_waits)) == (
        gate['delayed'], gate['total_gate_wait_ps'], gate['max_gate_wait_ps'])
    if mode == 'Light':
        assert all(b-a >= IO_GAP for a,b in zip(ticks,ticks[1:]))
        assert any(waits['FG'])
    else:
        assert not any(all_waits)
    by_type = {key:dict(requests=len(w), delayed=sum(v > 0 for v in w),
                        sum_ps=sum(w), maximum_ps=max(w)) for key,w in waits.items()}
    # The release ABI labels a copy admission COPY. Cardinality alone proves
    # a lower bound for its read/write split regardless of which requests waited.
    undelayed_copies = waits['COPY'].count(0)
    copy_bounds = {k:max(0,stats[k] - undelayed_copies) for k in ('copy_reads','copy_programs')}
    if mode == 'Light':
        assert min(copy_bounds.values()) > 0
    return dict(enabled=True, by_type=by_type, min_gap_ps=min(b-a for a,b in zip(ticks,ticks[1:])),
                delayed_copy_count_lower_bound=copy_bounds)


def isothermal_profile(folder):
    # Hold both layers at a common temperature to isolate the admission rule.
    profile = folder / 'isothermal-95C.thermal'
    profile.write_text('layers 2\nambient_mC 95000\ncapacity_nJ_per_K 100000\n'
                       'vertical_uW_per_K 625000\nsink_uW_per_K 2500000\nsample_ps 100000000\n'
                       'sense_pJ 0\nprogram_pJ 0\nerase_pJ 0\nlane_layers 0 1 0 1\nlayer_power_uW 0 0\n')
    return profile


def build_fixture(endpoint, queries, previous, folder):
    answers, traces, candidates, beams, gaps = [], [], [], [], []
    for q in queries:
        trace = []
        resident = ResidentMedia(None, folder, sample=trace, sample_all=True)
        resident.cuda_gaps = []
        endpoint.graph_trace = []
        answer, _ = endpoint.batch(q[None], resident, False)
        gaps.append(resident.cuda_gaps)
        beams.append(endpoint.graph_trace)
        answers.append(answer[0].copy())
        # Duplicate elimination in the CUDA frontier may change which lane owns
        # a repeated node. Per-round page sets identify the required graph reads.
        traces.append([set(map(int, group)) for group in trace])
        if endpoint.arm == 'ivf':
            candidates.append(endpoint.hids.copy())
    np.testing.assert_array_equal(answers, previous)
    pages = np.array(sorted(set.union(*(ids for trace in traces for ids in trace))), dtype=np.int64)
    slots = np.full(1_000_000, -1, dtype=np.int64)
    for half in (0, 1):
        slots[2 * pages + half] = 2 * np.arange(len(pages)) + half
    checksum = []
    (folder / 'pages.txt').write_text(''.join(f'{p}\n' for p in range(len(pages))))
    with (folder / 'payload.bin').open('wb') as stream:
        for page in pages:
            record = endpoint.base[page]
            stream.write(record.tobytes())
            checksum.append(digest(record))
    endpoint.physical_slots = slots
    # A fallback to host corpus data during replay must fail; every exact input
    # for device-side distance evaluation has to come from the sector returns.
    endpoint.base = None
    return answers, traces, candidates, pages, checksum, beams, gaps


def stack_profile(folder, dies):
    # One shared vertical position per die index across the two channels. These
    # synthetic RC and energy values exercise layer coupling; they are not fitted.
    if dies == 2:
        profile = folder / 'upper-power.thermal'
        profile.write_text('layers 2\nambient_mC 85000\ncapacity_nJ_per_K 100000\n'
                           'vertical_uW_per_K 625000\nsink_uW_per_K 2500000\nsample_ps 50000000\n'
                           'sense_pJ 300000\nprogram_pJ 3000000\nerase_pJ 3000000\n'
                           'lane_layers 0 1 0 1\nlayer_power_uW 0 5000000\n')
        return profile
    # A physical eight-die stack maps the channel-major die list to eight
    # distinct heights. The legacy pressure case has 16 logical lane sources.
    mapping = '0 2 4 6 1 3 5 7' if dies == 4 else '0 1 2 3 4 5 6 7 0 1 2 3 4 5 6 7'
    profile = folder / ('single-stack-eight.thermal' if dies == 4 else 'eight-high.thermal')
    profile.write_text('layers 8\nambient_mC 70000\ncapacity_nJ_per_K 100000\n'
                       'vertical_uW_per_K 625000\nsink_uW_per_K 2500000\nsample_ps 100000000\n'
                       'sense_pJ 344064\nprogram_pJ 3276800\nerase_pJ 3000000\n'
                       f'lane_layers {mapping}\n'
                       'layer_power_uW 0 0 0 0 0 0 0 0\n')
    return profile


def run_profile(server, folder, endpoint, queries, truth, fixture, dies, threshold, heated, name):
    answers, traces, candidates, pages, checksum, beams, gaps = fixture
    io_case = name in THERMAL_IO
    single_stack = name == SINGLE_STACK
    headroom = name == 'physical_headroom' or single_stack
    audit = name in AUDITS or io_case or single_stack
    samples = []
    core_links = 2 if dies == 2 else 1
    thermal = stack_profile(folder, dies) if dies in (4,8) or heated else None
    thermal_io = None
    if io_case:
        thermal = isothermal_profile(folder)
        if name != 'io_disabled':
            limits = (90000, 100000, 105000, 110000) if name == 'io_normal' else (85000, 90000, 100000, 110000)
            thermal_io = (*limits, IO_GAP, IO_TIMEOUT)
    retention = (86_400_000_000_000_000, 85_000, 1040) if thermal else None
    if heated:
        retention = (100_000_000_000, 85_000, 1040)
    ftl = [threshold, dies, core_links, 2_720_000, 20_000_000, 100_000_000, 1]
    trace = folder / (name + '.trace')
    with patch.dict(os.environ, {'HBF_FTL_TRACE': str(trace)} if audit else {}):
        media = VerifiedMedia(server, folder, image=folder / 'pages.txt', payload_image=folder / 'payload.bin',
                              ftl=ftl, ftl_pool=3, retention=retention, thermal_profile=thermal,
                              disturb_headroom=headroom, thermal_io=thermal_io, ocp_single_stack=single_stack,
                              sample=samples, sample_all=True)
    media.audit = audit
    media.digests = checksum
    records = []
    try:
        if heated:
            media.wait(43_000_000_000 - 1)
            media.send('RET')
            kind, notices, *_ = media.receive()
            assert kind == 'RET' and int(notices) > 0
        for j in QUERY_SEQUENCE:
            first = len(samples)
            if audit:
                media.cuda_gaps = iter(gaps[j])
            endpoint.graph_trace = []
            answer, times = endpoint.batch(queries[j:j+1], media, False)
            np.testing.assert_array_equal(answer[0], answers[j])
            assert endpoint.graph_trace == beams[j]
            order_changes = 0
            if endpoint.arm == 'ivf':
                np.testing.assert_array_equal(np.sort(endpoint.hids), np.sort(candidates[j]))
                order_changes = int(np.count_nonzero(endpoint.hids != candidates[j]))
            actual = [set(map(int, pages[a])) for a in samples[first:]]
            assert actual == traces[j]
            if audit:
                assert next(media.cuda_gaps, None) is None
            ordered_rounds = [sorted(group) for group in actual]
            trace_digest = hashlib.sha256(json.dumps(ordered_rounds, separators=(',', ':')).encode()).hexdigest()
            records.append(dict(query=j, candidate_order_changes=order_changes, answer=answer[0].tolist(),
                                checked_round_page_sets_sha256=trace_digest, demand_senses=media.senses,
                                recall_at_10=len(set(answer[0]) & set(truth[j])) / 10, fetch_rounds=len(actual),
                                logical_page_reads=sum(map(len, actual)),
                                physical_page_reads=sum(map(len, actual)), **times))
        stats = media.drain_ftl()
        assert bool(stats['refreshes']) == bool(threshold or heated) and stats['inflight'] == 0
        assert stats['pool']['free'] == 2 * dies * 3
        if audit:
            physical = media.physical_counts()
            assert physical['demand_senses'] == sum(row['demand_senses'] for row in records)
            assert physical['copy_senses'] == stats['copy_senses']
            assert physical['total_senses'] == physical['copy_senses'] + physical['demand_senses']
            if headroom:
                assert physical['peak_per_erase_epoch'] <= threshold
                assert physical['epochs_exceeding_x'] == physical['senses_above_x'] == 0
            elif name == 'physical_trigger':
                assert physical['peak_per_erase_epoch'] > threshold
                assert physical['epochs_exceeding_x'] > 0 and physical['senses_above_x'] > 0
            stats['physical'] = physical
        if thermal:
            assert bool(stats['retention']['notices']) == heated
            assert bool(stats['retention']['retention_refreshes']) == heated
            layers = stats['thermal_layers']
            assert len(layers) == (2*dies if single_stack else dies) and all(layer['senses'] > 0 for layer in layers)
            assert sum(layer['programs'] for layer in layers) == stats['copy_programs']
            assert sum(layer['erases'] for layer in layers) == stats['copy_erases']
            assert any(layer['temperature_mc'] > (85_000 if heated else 70_000) for layer in layers)
            if io_case:
                assert all(layer['temperature_mc'] == 95000 for layer in layers)
                assert stats['refreshes'] == stats['retention']['disturb_refreshes'] > 0
                assert len(records) == len(QUERY_SEQUENCE)
    finally:
        media.close()
    if audit:
        if io_case:
            stats['gate_trace'] = audit_gate(trace, name, stats, sum(r['logical_page_reads'] for r in records))
        stats['independent_event_ledger'] = audit_trace(trace, dies, threshold, physical, stats, io_case, single_stack)
    return dict(ftl_parameters=ftl, thermal_io_parameters=thermal_io, disturb_headroom=headroom,
                ocp_single_stack=single_stack,
                max_programmed_prefix_pages=(len(pages) + 32*dies-1) // (32*dies),
                modeled_gpu_wait_ps=[gaps[j] for j in QUERY_SEQUENCE] if audit else None,
                records=records, stats=stats)


def run_arm(args, arm, server_sha):
    archive = args.archive / 'graph-v1'
    queries = np.load(archive / 'query.npy', mmap_mode='r')[:2]
    truth = np.load(archive / 'truth.npy', mmap_mode='r')[:2]
    previous = np.load(archive / f'{arm}-b1-i24-p40-s0-n4-full-validation.npy')[:2]
    folder = args.out / arm
    folder.mkdir()
    endpoint = CheckedEndpoint(args.archive, archive, arm, 1, PROBES, ITERATIONS, args.native_library, None)
    try:
        fixture = build_fixture(endpoint, queries, previous, folder)
        report = dict(unique_corpus_pages=len(fixture[3]), queries=QUERY_SEQUENCE, queries_sha256=digest(queries),
                      payload_sha256=file_digest(folder / 'payload.bin'), baseline_archive_matched=True,
                      per_query_fetch_rounds=[len(t) for t in fixture[1]], profiles={})
        if any(name in AUDITS + THERMAL_IO + (SINGLE_STACK,) for name in args.profiles):
            path = folder / 'resident-corpus-page-rounds.json'
            path.write_text(json.dumps([[sorted(group) for group in trace] for trace in fixture[1]]) + '\n')
            report['resident_rounds'] = dict(file=path.name, sha256=file_digest(path))
            report['logical_page_reads_definition'] = ('Number of logical page requests, including repeated pages '
                                                       'in other rounds. Legacy physical_page_reads reports this '
                                                       'same count. Physical senses are reported by RD-PHYS.')
        for name in args.profiles:
            dies, threshold, heated = PROFILES[name]
            if name in ('physical_trigger', 'physical_headroom') + THERMAL_IO:
                # Two channels * two dies * sixteen banks. The compact fixture has
                # eight (IVF) or at most 66 (graph) pages in its programmed prefix.
                threshold = 12 if arm == 'ivf' else 96
                assert 0 < (len(fixture[3]) + 63) // 64 < threshold
            if name == SINGLE_STACK:
                threshold = 10 if arm == 'ivf' else 81
                assert (len(fixture[3]) + 127)//128 < threshold
            if name == 'eight_high_shared_link':
                # The compact IVF image has only two rows per physical block.
                threshold = 2 if arm == 'ivf' else 12
            assert file_digest(args.server) == server_sha
            profile = run_profile(args.server, folder, endpoint, queries, truth, fixture, dies, threshold, heated, name)
            assert file_digest(args.server) == server_sha
            report['profiles'][name] = profile
            print(f"{arm} {name}: {profile['stats']['refreshes']} refreshes", flush=True)
            (folder / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        paired = [report['profiles'][key] for key in AUDITS + THERMAL_IO if key in report['profiles']]
        for other in paired[1:]:
            assert other['modeled_gpu_wait_ps'] == paired[0]['modeled_gpu_wait_ps']
            for a, b in zip(other['records'], paired[0]['records'], strict=True):
                assert all(a[key] == b[key] for key in ('query', 'answer', 'checked_round_page_sets_sha256', 'refs'))
        if all(name in report['profiles'] for name in THERMAL_IO):
            off, normal, light = [report['profiles'][name] for name in THERMAL_IO]
            assert off['stats']['physical'] == normal['stats']['physical']
            assert [r['media_ps'] for r in off['records']] == [r['media_ps'] for r in normal['records']]
            assert sum(r['media_ps'] for r in light['records']) > sum(r['media_ps'] for r in off['records'])
        return report
    finally:
        endpoint.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('server', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--native-library', type=Path)
    parser.add_argument('--profiles', nargs='+', choices=PROFILES, default=list(PROFILES))
    args = parser.parse_args()
    args.server = args.server.resolve()
    args.archive = args.archive.resolve()
    args.out.mkdir()
    args.native_library = (args.native_library or args.archive / 'graph-v1/native256.so').resolve()
    server_sha = file_digest(args.server)
    with (args.archive / 'hbf-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), cupy=cp.__version__,
                      driver_api=cp.cuda.runtime.driverGetVersion(), runtime=cp.cuda.runtime.runtimeGetVersion(),
                      native_sha256=file_digest(args.native_library), server_sha256=server_sha,
                      checked='SHA256 of every page before CUDA scoring, per-round page sets, graph child IDs and ordered beam keys, IVF candidate ID sets, '
                              'ordered Top-10 vs resident execution and archive',
                      clock='CUDA intervals measured live. Physical audit profiles drive the modeled WAIT boundaries with '
                            'identical per-query CUDA intervals captured in the resident fixture, with ascending logical '
                            'page issue order in each round. media_ps measures modeled foreground wait.',
                      arms={arm: run_arm(args, arm, server_sha) for arm in ('ivf', 'graph-exact')})
    assert file_digest(args.server) == server_sha
    (args.out / 'verdict.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
