"""Exact exported-trace build differential; no tolerance or physical claim."""
import gzip, hashlib, json, pathlib, sys
from random_window_long import audit, protocol


def compare_case(reference, candidate, stem):
    assert stem in {f'{m}-{s}' for m in ('service-v2', 'payload-v3') for s in (256, 4096)}
    outputs = []
    for directory in (reference, candidate):
        status = json.loads((directory / (stem + '.status.json')).read_text())
        assert type(status.get('exit')) is int and status['exit'] == 0, 'incomplete execution'
        assert not status.get('timed_out', False), 'timed out execution'
        raw = gzip.decompress((directory / (stem + '.jsonl.gz')).read_bytes())
        stderr = (directory / (stem + '.stderr')).read_bytes()
        rows = raw.splitlines()
        assert rows and json.loads(rows[-1])['kind'] == 'summary', 'missing summary'
        assert b'trace_count=' in stderr and b'trace_digest=' in stderr, 'missing full device digest'
        outputs.append((raw, stderr))
    assert outputs[0] == outputs[1], 'full events/completions/device digest mismatch'
    return {'case': stem, 'exact_match': True,
            'stdout_sha256': hashlib.sha256(outputs[0][0]).hexdigest(),
            'stderr_sha256': hashlib.sha256(outputs[0][1]).hexdigest()}


def compare(reference, candidate):
    assert protocol(reference) == protocol(candidate)
    assert gzip.decompress((reference / 'input.gz').read_bytes()) == gzip.decompress((candidate / 'input.gz').read_bytes()), 'input mismatch'
    hashes = [json.loads((p / 'binary.json').read_text())['sha256'] for p in (reference, candidate)]
    assert all(len(h) == 64 and all(c in '0123456789abcdef' for c in h) for h in hashes)
    assert hashes[0] != hashes[1], 'same executable is not a build differential'
    # Structural accounting and independently derived rational window checks on BOTH.
    for p in (reference, candidate):
        audit(p)
    results = [compare_case(reference, candidate, f'{mode}-{size}')
               for mode in ('service-v2', 'payload-v3') for size in (256, 4096)]
    return {'valid': True, 'binary_sha256': hashes, 'cases': results,
            'scope': 'Exact build differential; shared EventLab core is not an independent device oracle',
            'hardware_calibrated': False, 'paper_curve_reproduced': False, 'performance_ready': False}


if __name__ == '__main__':
    reference, candidate, output = map(pathlib.Path, sys.argv[1:])
    output.write_text(json.dumps({'valid': False, 'performance_ready': False}))
    result = compare(reference, candidate)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print('PASS: four long-run sense/completion/device-digest differentials')
