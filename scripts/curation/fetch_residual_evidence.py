"""Restore the residual evidence Release bundle into a new isolated directory.

No pre-existing files are overwritten. Both the download and every archive
member must match the committed manifest before any output is published.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import urllib.request


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_path(value):
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or '..' in path.parts
            or '\\' in value or str(path) != value or value == '.'):
        raise ValueError(f'unsafe path: {value}')
    return path


def restore(manifest, archive_path, output):
    if output.exists() or output.is_symlink():
        raise ValueError('output must not exist; existing evidence will not be overwritten')
    if archive_path.stat().st_size != manifest['bytes'] or sha256(archive_path) != manifest['sha256']:
        raise ValueError('download size or SHA256 mismatch')
    expected = {}
    for row in manifest['files']:
        safe_path(row['path'])
        if row['path'] in expected:
            raise ValueError('duplicate manifest path')
        expected[row['path']] = row
    links = manifest.get('links', [])
    names = set(expected)
    for link in links:
        safe_path(link['path'])
        safe_path(link['target'])
        if link['path'] in names or link['target'] not in expected:
            raise ValueError('duplicate link or missing regular link target')
        names.add(link['path'])
    for name in names:
        if any(str(parent) in names for parent in PurePosixPath(name).parents):
            raise ValueError('file/link used as parent directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.residual-restore-', dir=output.parent) as temp:
        staging = Path(temp) / 'payload'
        staging.mkdir()
        seen = set()
        with tarfile.open(archive_path, 'r:gz') as archive:
            for member in archive:
                if (not member.isfile() or member.name not in expected or member.name in seen
                        or member.size != expected[member.name]['bytes']):
                    raise ValueError(f'unexpected member or size: {member.name}')
                target = staging / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open('xb') as destination:
                    shutil.copyfileobj(source, destination, 1024 * 1024)
                if sha256(target) != expected[member.name]['sha256']:
                    raise ValueError(f'member SHA256 mismatch: {member.name}')
                target.chmod(expected[member.name].get('mode', 0o644) & 0o777)
                seen.add(member.name)
        if seen != set(expected):
            raise ValueError('incomplete archive')
        for link in links:
            target = staging / link['target']
            destination = staging / link['path']
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(os.path.relpath(target, destination.parent))
            if sha256(destination) != expected[link['target']]['sha256']:
                raise ValueError('restored link target mismatch')
        (staging / 'BUNDLE_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
        # mkdir is exclusive: even an empty existing destination is never replaced.
        output.mkdir(exist_ok=False)
        try:
            for child in staging.iterdir():
                child.rename(output / child.name)
        except BaseException:
            shutil.rmtree(output)
            raise
    return {'files': len(seen), 'links': len(links), 'verified_bytes': sum(r['bytes'] for r in expected.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--archive', type=Path, help='verify an already downloaded archive instead of downloading')
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error('output must not exist')
    repo = Path(__file__).resolve().parents[2]
    manifest = json.loads((repo / 'manifests/residual-evidence-20261208.json').read_text())
    if args.archive:
        result = restore(manifest, args.archive, args.out)
    else:
        with tempfile.TemporaryDirectory(prefix='hbf-release-download-') as temp:
            archive = Path(temp) / 'bundle.tar.gz'
            with urllib.request.urlopen(manifest['url'], timeout=120) as response, archive.open('xb') as stream:
                remaining = manifest['bytes'] + 1
                while remaining:
                    block = response.read(min(1024 * 1024, remaining))
                    if not block:
                        break
                    stream.write(block)
                    remaining -= len(block)
            result = restore(manifest, archive, args.out)
    print(json.dumps({'output': str(args.out), **result}, sort_keys=True))


if __name__ == '__main__':
    main()
