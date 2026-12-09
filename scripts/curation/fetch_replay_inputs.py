"""Download and verify the frozen replay input bundle into a new directory."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bundle', choices=('live-v1', 'prefetch-causal'), default='live-v1')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output must not exist; existing evidence will not be overwritten')
    repo = Path(__file__).resolve().parents[2]
    filename = {'live-v1': 'resident-live-v1-inputs.json', 'prefetch-causal': 'prefetch-causal-audit-inputs.json'}[args.bundle]
    manifest = json.loads((repo / 'manifests' / filename).read_text())
    with urllib.request.urlopen(manifest['url'], timeout=120) as response:
        data = response.read(manifest['bytes'] + 1)
    if len(data) != manifest['bytes'] or hashlib.sha256(data).hexdigest() != manifest['sha256']:
        raise ValueError('download size or SHA256 mismatch')
    expected = {r['path']: r for r in manifest['files']}
    verified = set()
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if (not member.isfile() or path.is_absolute() or '..' in path.parts
                    or member.name not in expected or member.name in verified):
                raise ValueError(f'unexpected archive member: {member.name}')
            record = expected[member.name]
            if member.size != record['bytes']:
                raise ValueError(f'member size mismatch: {member.name}')
            h = hashlib.sha256()
            with archive.extractfile(member) as stream:
                for chunk in iter(lambda: stream.read(1048576), b''):
                    h.update(chunk)
            if h.hexdigest() != record['sha256']:
                raise ValueError(f'member hash mismatch: {member.name}')
            verified.add(member.name)
    if set(verified) != set(expected):
        raise ValueError('incomplete archive')
    args.out.mkdir(parents=True, exist_ok=False)
    import shutil
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        for member in archive:
            target = args.out / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open('xb') as output:
                shutil.copyfileobj(source, output, length=1048576)
    (args.out / 'BUNDLE_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Verified {len(verified)} files in {args.out}')


if __name__ == '__main__':
    main()
