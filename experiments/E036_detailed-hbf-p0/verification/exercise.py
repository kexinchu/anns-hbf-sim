"""Run T126 cases on a built simulator, independent of A's producer and test runner."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from independent import audit, ceil_div, check, frozen_prefix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
BASE = dict(channels=1, dies=4, banks=4, cores=1, core_bytes_ns=79, tr_ps=200000,
            mocs=256, mocs_supported=256, qd=32, mode='burst', burst_cap=1, egress_bytes=32768,
            egress_entries=8)
RANGES = [(0, 0, 64), (4, 1, 63), (8, 62, 2), (12, 63, 1), (16, 3, 57), (20, 9, 2)]


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, obj):
    with path.open('x') as out:
        json.dump(obj, out, sort_keys=True, indent=2)
        out.write('\n')


def cases():
    def task(key, trace, *, fail=False, **changes):
        return key, trace, {**BASE, **changes}, fail

    rows = [(i, 0, 1) for i in range(16)]
    for name, changes in [('shared', {}), ('parallel', {'cores': 4}), ('single', {'dies': 1, 'banks': 1}),
                          ('slower', {'tr_ps': 1000000}), ('narrow', {'core_bytes_ns': 19})]:
        yield task(name, rows, **changes)
    for mode in ['split', 'burst']:
        yield task('ranges-' + mode, RANGES, mode=mode)
        yield task('one-' + mode, [(ch, 0, 64) for ch in range(4)], mode=mode, channels=4, mocs=1)
        yield task('frozen-' + mode, frozen_prefix(ROOT, 79), mode=mode, channels=16, banks=16, cores=2, qd=7)
    yield task('defaults', [(0, 0, 64)], mode='split', burst_cap=0, channels=16, banks=16,
               core_bytes_ns=16, tr_ps=20000000, qd=64)
    limit = 3 * 2 * 2 * 256 * 512
    yield task('address-edge', [(3071, 63, 1), (3072, 0, 64), (limit - 1, 62, 2)], channels=3, dies=2,
               banks=2, cores=2)
    yield task('bad-capacity', [(limit, 0, 1)], channels=3, dies=2, banks=2, cores=2, fail=True)
    yield task('fixed-offset', [(p, 0, 1) for p in range(300)], qd=300, mocs=512, mocs_supported=512, tr_ps=20000000)
    yield task('full-window', [(p, 0, 64) for p in range(6)], mode='split', tr_ps=20000000)
    yield task('id-pressure', [(p, 0, 1) for p in range(256)] + [(256, 0, 64)], mode='split',
               qd=257, mocs=512, mocs_supported=512, tr_ps=20000000)
    yield task('rollover', [(p, 0, 64) for p in range(257)], mode='split', qd=4)
    yield task('page-window', [(p, 0, 64) for p in range(3)], mode='split', qd=1)
    yield task('hot', [(p, 5, 3) for p in [0, 1, 0, 2, 1, 0]], dies=1, banks=1, qd=1)
    yield task('same-page', [(27, i, 64 - i) for i in range(20)], qd=20, egress_bytes=4096)
    for capacity in [4096, 32768]:
        yield task('egress-' + str(capacity), [(p, 0, 64) for p in range(16)], cores=4,
                   egress_bytes=capacity, core_bytes_ns=4096, tr_ps=50)
    yield task('entry-only', [(p, 0, 64) for p in range(16)], cores=4,
               egress_entries=1, core_bytes_ns=4096, tr_ps=50)
    yield task('eviction', [(p, 0, 64) for p in [1,2,3,0,2,1,0,3,4,5,6,7,8,9]], dies=1,
               banks=1, egress_bytes=4096, core_bytes_ns=4096, tr_ps=50)
    yield task('split-no-cap', [(3, 62, 2)], mode='split', burst_cap=0, egress_bytes=64)
    for key, trace in [('cross', [(0, 63, 2)]), ('zero', [(0, 20, 0)]), ('outside', [(0, 64, 1)]),
                       ('wide', [(0, 0, 65)]), ('negative', [(-1, 0, 1)]),
                       ('overflow', [(2**64 - 1, 0, 1)]), ('tokens', '0 0 1 garbage\n'),
                       ('truncated', '0 0 1\n5 12\n')]:
        yield task('bad-' + key, trace, fail=True)
    for key, changes in [('mocs', {'mocs': 128}), ('cap', {'burst_cap': 0}), ('support', {'mocs': 512}),
                         ('egress', {'egress_bytes': 4095}), ('rate', {'core_bytes_ns': 0}),
                         ('support-code', {'mocs': 1, 'mocs_supported': 128}),
                         ('small-split', {'mode': 'split', 'burst_cap': 0, 'egress_bytes': 63}),
                         ('tr', {'tr_ps': 0}), ('topology', {'cores': 5}), ('window', {'qd': 0})]:
        yield task('bad-' + key, [(0, 0, 64)], fail=True, **changes)


def controls(rows, trace, cfg):
    """Modify only in-memory copies, retaining native raw data on disk."""
    failures = {}
    for kind, field, delta in [('beat', 'token', 1), ('beat', 'at_ps', -1), ('core', 'bytes', -64),
                               ('core', 'end_ps', -1), ('egress-ready', 'egress_bytes', -1),
                               ('delivered', 'at_ps', -1), ('sector', 'addr', 64),
                               ('sense-media-finish', 'at_ps', -1)]:
        altered = list(rows)
        pos = next(i for i, r in enumerate(rows) if r['kind'] == kind)
        altered[pos] = {**rows[pos], field: rows[pos][field] + delta}
        try:
            audit(altered, trace, cfg)
        except AssertionError as exc:
            failures[f'{kind}.{field}'] = str(exc)
    check(len(failures) == 8, f'mutations escaping oracle {failures}')
    return failures


def crosscheck(values):
    def value(name, key):
        return values[name][key]

    # Closed forms for cold synchronous one-beat pages and long saturated links.
    # With four buses, die groups first become ready 252 ps apart. A 341 ps
    # response occupies the link longer, so four final beats serialize.
    bus, beat, page = ceil_div(4096000,79), ceil_div(64000,188), ceil_div(4096000,188)
    clock = {
        'single': 163 + 16*(200000 + bus) + beat + 100,
        'shared': 163 + 200000 + 16*bus + beat + 100,
        'parallel': 163 + 200000 + 4*bus + 4*beat + 100,
        'narrow': 163 + 200000 + 16*ceil_div(4096000,19) + beat + 100,
        'slower': 163 + 1000000 + 16*bus + beat + 100,
        'one-split': 64*(163 + beat + 100) + 200000 + bus + 63*100,
        'one-burst': 163 + 200000 + bus + page + 100,
        'egress-32768': 163 + 50 + 1000 + 16*page + 100,
        'egress-4096': 163 + 50 + 1000 + 16*(page + 100),
    }
    tests = {
        'bank-serial': value('single', 'peak_banks') == 1,
        'independent-banks': value('shared', 'peak_banks') == 16,
        'cold': all(value(n, 'senses') == 16 for n in ['single','shared','parallel','slower','narrow']),
        'parallel-core': value('parallel','elapsed_ps') < value('shared','elapsed_ps') < value('single','elapsed_ps'),
        'slower-tr': value('shared','elapsed_ps') < value('slower','elapsed_ps'),
        'narrow-core': value('shared','elapsed_ps') < value('narrow','elapsed_ps'),
        'mocs-1': all(value('one-' + m, 'peak_all') == 4 for m in ['split', 'burst']),
        'mocs-256': value('full-window', 'peak_accepted') == 256,
        'no-hidden-cap': value('fixed-offset', 'peak_accepted') == 300 and value('id-pressure', 'peak_accepted') == 320,
        'wrap-14-bit': value('rollover', 'commands') == 16448,
        'page-window': value('page-window','peak_qd') == 1 and value('page-window','peak_accepted') == 64,
        'cache-fifo': value('hot','senses') == 4 and value('same-page','senses') == 1,
        'limited-egress': value('egress-4096','peak_entries') == 1 and value('egress-32768','peak_entries') == 8
                           and value('egress-4096','elapsed_ps') > value('egress-32768','elapsed_ps'),
        'limited-entries': value('entry-only','elapsed_ps') == value('egress-4096','elapsed_ps'),
        'prefix': all(value('frozen-' + m,'senses') == 79 and value('frozen-' + m,'bytes') == 3152 * 64
                      for m in ['split', 'burst']),
    }
    for key, expected in clock.items():
        tests['closed-form-' + key] = value(key, 'elapsed_ps') == expected
    return tests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_name')
    parser.add_argument('--binary', type=Path, default=ROOT / 'build/e036/hbf_detailed_read')
    parser.add_argument('--only', nargs='+')
    args = parser.parse_args()
    check(args.run_name.isidentifier(), 'provide an unused simple run name')
    binary = args.binary.resolve(strict=True)
    out = HERE / args.run_name
    out.mkdir()
    files = [Path(__file__), HERE / 'independent.py', binary, ROOT/'src/hbf_detailed_read.cpp',
             ROOT / 'scripts/detailed_read_overlay.py', ROOT / 'scripts/prepare_eventlab.py']
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in files}
    write_json(out / 'host.json', dict(argv=sys.argv, utc=datetime.now(timezone.utc).isoformat(),
                                     python=platform.python_version(), platform=platform.platform(),
                                     hashes=hashes, cpu=sorted(os.sched_getaffinity(0)), gpu=os.getenv('CUDA_VISIBLE_DEVICES')))
    results, failed = {}, {}
    for name, trace, cfg, invalid in cases():
        if args.only and name not in args.only:
            continue
        test = out / name
        test.mkdir()
        payload = trace if isinstance(trace, str) else ''.join(f'{p} {a} {n}\n' for p, a, n in trace)
        (test/'input.tsv').write_text(payload)
        cmd = [str(binary)]
        if name != 'defaults':
            for key, value in cfg.items():
                cmd += ['--' + key.replace('_', '-'), str(value)]
        write_json(test/'argv.json', cmd)
        try:
            with (test/'stdout.jsonl').open('xb') as stdout, (test/'stderr.log').open('xb') as stderr:
                run = subprocess.run(cmd, input=payload.encode(), cwd=test, timeout=25, stdout=stdout, stderr=stderr)
            write_json(test/'exit.json', dict(exit=run.returncode, expected_reject=invalid))
            if invalid:
                check(run.returncode > 0 and (test/'stderr.log').stat().st_size, 'missing explicit rejection')
                results[name] = 'rejected'
                continue
            check(run.returncode == 0, 'unexpected simulator failure, see stderr')
            with (test/'stdout.jsonl').open() as stream:
                events = [json.loads(s) for s in stream]
            results[name] = audit(events, trace, cfg)
            if name == 'hot':
                # Two FIFO slots, hit does not refresh the insertion order.
                check([x['row'] for x in events if x['kind'] == 'sense-issue'] == [0,1,2,0],
                      'unexpected bank cache replacement order')
            if name == 'ranges-burst':
                write_json(test/'mutations.json', controls(events, trace, cfg))
        except Exception as issue:
            failed[name] = f'{type(issue).__name__}: {issue}'
    if not args.only and not failed:
        assertions = crosscheck(results)
        write_json(out/'crosschecks.json', assertions)
        for key, ok in assertions.items():
            if not ok:
                failed[key] = 'cross-case disagreement'
    check(hashes == {str(path.relative_to(ROOT)): sha(path) for path in files}, 'sources changed during test')
    check(results or failed, 'unknown case')
    write_json(out / 'results.json', dict(cases=results, failures=failed))
    with (out/'checksums.sha256').open('x') as manifest:
        for path in sorted(out.rglob('*')):
            if path.is_file() and path.name != 'checksums.sha256':
                print(sha(path), path.relative_to(out), sep='  ', file=manifest)
    print(out.name, len(results), 'cases verified', failed)
    sys.exit(bool(failed))


if __name__ == '__main__':
    main()
