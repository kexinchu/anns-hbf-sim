"""Verify all archived files in one streaming pass; retain small review artifacts."""
from pathlib import Path
import hashlib
import json
import tarfile

archive = Path('results.tgz')
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

observed = {}
manifest = None
keep = {
    'REPORT.md', 'summary.json', 'FINAL_ACCEPTANCE.json', 'MANIFEST.json',
    'INPUT_MANIFEST.json', 'ENVIRONMENT.json', 'GT_PROVENANCE.json',
    'quality-beam128.json', 'quality-beam256.json', 'run.log',
}
with tarfile.open(archive, 'r|gz') as tar:
    for member in tar:
        assert member.isfile(), member.name
        assert not Path(member.name).is_absolute() and '..' not in Path(member.name).parts
        source = tar.extractfile(member)
        h = hashlib.sha256()
        size = 0
        chunks = []
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            h.update(block)
            size += len(block)
            if member.name in keep:
                chunks.append(block)
        assert size == member.size
        assert member.name not in observed
        observed[member.name] = {'bytes': size, 'sha256': h.hexdigest()}
        if member.name in keep:
            payload = b''.join(chunks)
            Path(member.name).write_bytes(payload)
            if member.name == 'MANIFEST.json':
                manifest = json.loads(payload)
assert manifest is not None
assert set(observed) == set(manifest) | {'MANIFEST.json'}
for name, expected in manifest.items():
    assert observed[name] == expected, name
result = {'status': 'PASS', 'archive_sha256': digest(archive),
          'archive_bytes': archive.stat().st_size,
          'verified_files': len(manifest), 'verified_uncompressed_bytes':
          sum(v['bytes'] for v in observed.values())}
Path('LOCAL_VERIFICATION.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
