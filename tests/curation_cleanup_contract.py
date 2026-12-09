"""Exercise cleanup guards in disposable repositories, never the real sources."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

repo = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='hbf-cleanup-guards-') as tmp:
    base = Path(tmp); root = base / 'sources'; archive = root / 'anns-hbf-sim'; clone = base / 'clone'
    archive.mkdir(parents=True); clone.mkdir()
    def git(where, *args):
        return subprocess.check_output(['git', '-C', str(where), '-c', 'user.name=Fixture',
            '-c', 'user.email=fixture@example.invalid', *args], stderr=subprocess.DEVNULL)
    git(root, 'init'); git(clone, 'init')
    records = []
    payload = b'frozen evidence\n'
    for name in ['good', 'changed', 'tracked', 'symlink']:
        src = root / 'old' / name; dst = archive / 'saved' / name; remote = clone / 'saved' / name
        for p in [src, dst, remote]:
            p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(payload)
        records.append({'source': 'old/' + name, 'integrated_target': 'saved/' + name,
            'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload), 'integration': 'git-candidate'})
    (root / 'old/changed').write_bytes(b'new user changes\n')
    (archive / 'saved/symlink').unlink()
    (archive / 'saved/symlink').symlink_to(root / 'old/symlink')
    git(root, 'add', 'old/tracked'); git(root, 'commit', '-m', 'track protected file')
    (clone / 'manifests').mkdir()
    (clone / 'manifests/research-assets.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    git(clone, 'add', 'saved', 'manifests'); git(clone, 'commit', '-m', 'fixture')
    commit = git(clone, 'rev-parse', 'HEAD').decode().strip()
    report = base / 'cleanup.json'
    subprocess.run([sys.executable, str(repo / 'scripts/curation/cleanup_source_duplicates.py'),
        '--source-root', str(root), '--archive', str(archive), '--verified-clone', str(clone),
        '--commit', commit, '--report', str(report), '--apply'], check=True, capture_output=True)
    result = {r['source']: r['status'] for r in json.loads(report.read_text())['files']}
    assert result['old/good'] == 'deleted-verified-duplicate'
    assert not (root / 'old/good').exists()
    assert result['old/changed'] == 'retained-missing-or-changed'
    assert (root / 'old/changed').read_bytes() == b'new user changes\n'
    for name in ['tracked', 'symlink']:
        assert result['old/' + name] == 'retained-path-or-tracked-guard'
        assert (root / 'old' / name).read_bytes() == payload
    assert (archive / 'saved/good').read_bytes() == (clone / 'saved/good').read_bytes() == payload
print('PASS: committed duplicate deleted; modified, tracked and symlink cases retained; archive and clone untouched')
