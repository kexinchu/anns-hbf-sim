"""Reject late errors even when the first windows and success metadata match."""
import gzip, json, pathlib, re, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from random_window_build_diff import compare_case, compare
reference = ROOT / 'calibration/random-window-v2'
checked = reference / 'check-o2'
stem = 'service-v2-256'
assert compare_case(reference, checked, stem)['exact_match']
with tempfile.TemporaryDirectory() as tmp:
    target = pathlib.Path(tmp)
    originals = {suffix: (checked / (stem + suffix)).read_bytes()
                 for suffix in ('.status.json', '.jsonl.gz', '.stderr')}
    raw = gzip.decompress(originals['.jsonl.gz'])
    rows = [json.loads(x) for x in raw.splitlines()]
    late = next(i for i in range(len(rows)-2, -1, -1) if rows[i]['kind'] == 'request')
    lines = raw.splitlines(keepends=True)
    lines[late] = re.sub(rb'("complete_ps":)([0-9]+)',
                         lambda m: m[1] + str(int(m[2])+1).encode(), lines[late])
    altered = b''.join(lines)
    assert altered != raw and lines[:late] == raw.splitlines(keepends=True)[:late]
    variants = [('.status.json', b'{"exit":1}'),
                ('.status.json', b'{"exit":false}'),
                ('.status.json', b'{"exit":0,"timed_out":true}'),
                ('.jsonl.gz', gzip.compress(b'\n'.join(raw.splitlines()[:-1])+b'\n')),
                ('.jsonl.gz', gzip.compress(altered)),
                ('.jsonl.gz', (reference/'payload-v3-256.jsonl.gz').read_bytes()),
                ('.stderr', originals['.stderr'].replace(b'trace_digest=', b'bad_digest=')),
                ('.stderr', originals['.stderr'] + b'changed digest\n')]
    for suffix, value in variants:
        for s, data in originals.items(): (target / (stem+s)).write_bytes(data)
        (target / (stem+suffix)).write_bytes(value)
        try: compare_case(reference, target, stem)
        except (AssertionError, KeyError): pass
        else: raise AssertionError('corrupt differential accepted: '+suffix)
try: compare(reference, reference)
except AssertionError as e: assert 'same executable' in str(e)
else: raise AssertionError('self comparison accepted')
print('PASS: archived full CHECK/index match; eight late/status/mode/digest negatives and self-comparison rejected')

# Decomposition independently checked by interval clipping with exact rationals.
from fractions import Fraction
from random_window_tail_factors import last_window, factors
for mode in ('service-v2', 'payload-v3'):
    for size in (256,4096):
        paths = [ROOT/f'calibration/turnover-v3/20261124/results/{mode}-{size}-3072-random.jsonl.gz',
                 ROOT/f'calibration/random-window-v1/guard/{mode}-{size}.jsonl.gz']
        for path in paths:
            req = [json.loads(l) for l in gzip.open(path,'rt') if '"kind":"request"' in l]
            a,b = req[9215]['complete_ps'],req[12287]['complete_ps']
            clipped_area = sum(max(0,min(b,r['complete_ps'])-max(a,r['submit_ps'])) for r in req)
            assert last_window(path) == (Fraction(clipped_area,b-a),Fraction(clipped_area,3072),b-a)
for case in factors()['cases']:
    assert Fraction(case['bandwidth_ratio']) == Fraction(case['occupancy_ratio'])*Fraction(case['inverse_window_residence_cost_ratio'])
print('PASS: eight exact independent residence integrals and four tail-factor identities')

# CLI must invalidate an earlier success before any comparison can fail.
import subprocess
with tempfile.TemporaryDirectory() as tmp:
    verdict = pathlib.Path(tmp)/'verdict.json'
    verdict.write_text('{"valid":true}')
    failed = subprocess.run([sys.executable,str(ROOT/'scripts/random_window_build_diff.py'),
                             str(reference),str(reference),str(verdict)],capture_output=True)
    assert failed.returncode != 0
    assert json.loads(verdict.read_text()) == {'valid':False,'performance_ready':False}
print('PASS: failed CLI comparison invalidates stale success')

# Actual 1800s CHECK timeout is NEVER a valid full comparison. Its captured
# prefix is informative only, and a one-byte mutation must break that claim.
attempt = ROOT/'calibration/random-window-build-v1/check-attempt'
try: compare(reference, attempt)
except AssertionError: pass
else: raise AssertionError('actual incomplete CHECK run accepted as full validation')
partial = gzip.decompress((attempt/'service-v2-4096.jsonl.gz').read_bytes())
whole = gzip.decompress((reference/'service-v2-4096.jsonl.gz').read_bytes())
assert 0 < len(partial) < len(whole) and whole.startswith(partial)
assert not whole.startswith(partial[:-1]+bytes([partial[-1]^1]))
assert not json.loads((attempt/'diagnosis.json').read_text())['valid']
print('PASS: actual timeout rejected as full validation; exact prefix retained; corrupt prefix rejected')
assert compare_case(reference, ROOT/'calibration/random-window-build-v1/check-payload256', 'payload-v3-256')['exact_match']
print('PASS: newly completed payload-v3/256 long CHECK/index match')

# CHECK implementation optimization: bounded 4KiB pairs are not full long runs.
optimized = ROOT/'calibration/check-scan-v1'
protocol = json.loads((optimized/'protocol.json').read_text())
assert protocol['binaries']['before'] != protocol['binaries']['after']
assert protocol['partial_4096_does_not_close_full_long_run'] is True
report = json.loads((optimized/'comparison.json').read_text())
assert report['full_4096_long_run_completed'] is False
assert report['hardware_calibrated'] is False and report['performance_ready'] is False
assert len(report['cases']) == len(protocol['cases']) == 4
for case, result in zip(protocol['cases'], report['cases']):
    assert result['case'] == case and result['exact_stdout_stderr'] is True
    stem = f"{case['mode']}-{case['bytes']}"
    observed = []
    for label in ('before', 'after'):
        status = json.loads((optimized/f'{stem}-{label}.status.json').read_text())
        assert type(status['exit']) is int and status['exit'] == 0
        assert not status.get('timed_out', False)
        raw = gzip.decompress((optimized/f'{stem}-{label}.jsonl.gz').read_bytes())
        rows = [json.loads(line) for line in raw.splitlines()]
        assert rows[-1]['kind'] == 'summary'
        assert rows[-1]['requests'] == case['requests']
        assert sum(r['kind'] == 'request' for r in rows) == case['requests']
        observed.append((raw, (optimized/f'{stem}-{label}.stderr').read_bytes()))
    assert observed[0] == observed[1]
print('PASS: four complete before/after CHECK pairs; bounded 4KiB scope retained')

# All four FULL 24,704-parent CHECK runs are now available, including both 4KiB cases.
long_checked=ROOT/'calibration/random-window-check-v3'
full=compare(reference,long_checked)
assert full==json.loads((long_checked/'full-build-diff.json').read_text())
assert len(full['cases'])==4 and all(c['exact_match'] for c in full['cases'])
assert not full['hardware_calibrated'] and not full['paper_curve_reproduced'] and not full['performance_ready']
stem='payload-v3-4096'
with tempfile.TemporaryDirectory() as tmp:
    target=pathlib.Path(tmp)
    for suffix in ('.status.json','.jsonl.gz','.stderr'):
        (target/(stem+suffix)).write_bytes((long_checked/(stem+suffix)).read_bytes())
    raw=gzip.decompress((target/(stem+'.jsonl.gz')).read_bytes())
    lines=raw.splitlines(keepends=True)
    late=next(i for i in range(len(lines)-2,-1,-1) if json.loads(lines[i])['kind']=='request')
    original=lines[late]
    lines[late]=re.sub(rb'("complete_ps":)([0-9]+)',lambda m:m[1]+str(int(m[2])+1).encode(),original)
    assert original!=lines[late] and b''.join(lines[:late])==raw[:sum(map(len,lines[:late]))]
    (target/(stem+'.jsonl.gz')).write_bytes(gzip.compress(b''.join(lines)))
    try:compare_case(reference,target,stem)
    except AssertionError:pass
    else:raise AssertionError('late full 4KiB corruption accepted')
print('PASS: all four full CHECK/index traces and device digests match; late 4KiB corruption rejected')
