"""Delete only old source duplicates proven present in an independent clone.

Dry-run by default. Never deletes integrated files, artifacts or whole directories.
Requires the expected merged commit and compares Git blobs as well as disk bytes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--verified-clone', type=Path, required=True)
    p.add_argument('--commit', required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--apply', action='store_true')
    a = p.parse_args()
    root, archive, clone = [v.resolve() for v in (a.source_root, a.archive, a.verified_clone)]
    if archive == clone or not archive.is_relative_to(root) or clone.is_relative_to(root):
        raise ValueError('require an archive under source-root and an independent clone outside it')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(clone), *args])
    if git('rev-parse', a.commit + '^{commit}').decode().strip() != a.commit:
        raise ValueError('commit must be a full verified commit SHA')
    object_format = git('rev-parse', '--show-object-format').decode().strip()
    def blob_id(path):
        h = hashlib.new(object_format)
        h.update(f'blob {path.stat().st_size}\0'.encode())
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(1048576), b''):
                h.update(chunk)
        return h.hexdigest()
    tree = {}
    for entry in git('ls-tree', '-rz', a.commit).split(b'\0'):
        if entry:
            meta, name = entry.split(b'\t', 1)
            mode, kind, oid = meta.decode().split()
            if kind == 'blob' and mode in ('100644', '100755'):
                tree[name.decode()] = oid
    parent_tracked = set(subprocess.check_output(
        ['git', '-C', str(root), 'ls-files', '-z', '--full-name']).decode().split('\0'))
    parent = Path(subprocess.check_output(['git', '-C', str(root), 'rev-parse', '--show-toplevel']).decode().strip())
    records = []
    for line in (clone / 'manifests/research-assets.jsonl').open():
        r = json.loads(line)
        if r['integration'] != 'git-candidate':
            continue
        src = root / r['source']
        if src.resolve().is_relative_to(archive):
            continue
        rel = r['integrated_target']; dst = archive / rel; remote = clone / rel
        row = {'source': r['source'], 'target': rel, 'sha256': r['sha256'], 'bytes': r['bytes']}
        if not src.exists():
            row['status'] = 'absent-before-run'
        elif (not src.resolve().is_relative_to(root) or src.is_symlink()
              or dst.is_symlink() or remote.is_symlink()
              or not dst.resolve().is_relative_to(archive) or not remote.resolve().is_relative_to(clone)
              or str(src.relative_to(parent)) in parent_tracked):
            row['status'] = 'retained-path-or-tracked-guard'
        elif rel not in tree or any(not x.is_file() or sha(x) != r['sha256'] for x in (src, dst, remote)):
            row['status'] = 'retained-missing-or-changed'
        elif blob_id(remote) != tree[rel]:
            row['status'] = 'retained-not-committed-bytes'
        else:
            row['status'] = 'verified-delete-candidate'
        records.append(row)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    # Persist the complete plan before the first unlink, then journal each result.
    a.report.write_text(json.dumps({'commit': a.commit, 'apply': a.apply, 'files': records}, indent=2) + '\n')
    journal = a.report.with_suffix('.journal.jsonl')
    if a.apply:
        with journal.open('x') as log:
            for row in records:
                if row['status'] != 'verified-delete-candidate':
                    continue
                src = root / row['source']
                if src.is_symlink() or sha(src) != row['sha256']:
                    raise ValueError(f'source changed after preflight: {src}')
                src.unlink()
                row['status'] = 'deleted-verified-duplicate'
                log.write(json.dumps(row) + '\n'); log.flush()
        a.report.write_text(json.dumps({'commit': a.commit, 'apply': True, 'files': records}, indent=2) + '\n')
    from collections import Counter
    print(json.dumps(dict(Counter(r['status'] for r in records)), indent=2))


if __name__ == '__main__':
    main()
