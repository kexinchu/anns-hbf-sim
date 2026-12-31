"""Replay archived E037 read events against a new detailed CLI."""
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
E037 = ROOT / 'experiments/E037_hbf-sg3-validation'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(executable):
    checks = []
    for row in json.loads((E037 / 'analysis/tests/differential.json').read_text()):
        raw = E037 / 'results' / (row['suite'] + '-001') / 'raw'
        case = row['name']
        items = map(json.loads, (raw / 'cases.jsonl').read_text().splitlines())
        item, = (x for x in items if x['name'] == case)
        data = gzip.decompress((raw / (case + '.tsv.gz')).read_bytes())
        assert sha(data) == item['input_sha256']
        new = subprocess.check_output([executable, *item['argv']], input=data, timeout=20)
        assert new == gzip.decompress((raw / (case + '.jsonl.gz')).read_bytes())
        assert sha(new) == row['sha256'] == item['output_sha256']
        checks.append([row['suite'], case, row['sha256']])
    assert len(checks) == 10
    return dict(binary=sha(executable.read_bytes()), full_events_match=checks)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('run without -O')
    with open('/tmp/anns-hbf-e031-cpu.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(json.dumps(check(Path(sys.argv[1]).resolve()), indent=2))
