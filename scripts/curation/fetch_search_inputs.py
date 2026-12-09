"""Fetch frozen search inputs with streaming hashes; never runs a search.

Each group is explicit. --verify-only downloads to a hash sink without retaining
files. Full downloads require a new output directory and sufficient free space.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import urllib.request


def transfer(record, sink=None, combined=None, ranged=False):
    headers = {}
    if ranged:
        start = record['range_start']
        headers['Range'] = f"bytes={start}-{start + record['bytes'] - 1}"
    request = urllib.request.Request(record['url'], headers=headers)
    h = hashlib.sha256(); size = 0
    with urllib.request.urlopen(request, timeout=120) as response:
        if ranged:
            expected = f"bytes {record['range_start']}-{record['range_start'] + record['bytes'] - 1}/"
            if response.status != 206 or not response.headers.get('Content-Range', '').startswith(expected):
                raise ValueError('server did not honor the exact byte range')
        while size < record['bytes']:
            block = response.read(min(8 * 1024 * 1024, record['bytes'] - size))
            if not block:
                raise ValueError('truncated download')
            size += len(block); h.update(block)
            if combined is not None:
                combined.update(block)
            if sink is not None:
                sink.write(block)
        if response.read(1):
            raise ValueError('download exceeds declared size')
    if h.hexdigest() != record['sha256']:
        raise ValueError('download SHA256 mismatch')
    return {'bytes': size, 'sha256': h.hexdigest(), 'url': record['url']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group', choices=['search-layout', 'runtime', 'graph', 'base', 'blockgraph-pq', 'native-index'], required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args()
    if not a.verify_only and (a.out is None or a.out.exists()):
        p.error('download requires --out pointing to a new directory')
    repo = Path(__file__).resolve().parents[2]
    meta = json.loads((repo / 'manifests/recovered-search-inputs.json').read_text())
    key = a.group.replace('-', '_'); record = meta[key]
    if not a.verify_only:
        parent = a.out.parent.resolve()
        while not parent.exists():
            parent = parent.parent
        needed = record['bytes'] + sum(x['bytes'] for x in record.get('members', []))
        if shutil.disk_usage(parent).free < needed + 256 * 1024 * 1024:
            raise ValueError(f'need at least {needed + 256 * 1024 * 1024} free bytes')
        a.out.mkdir(parents=True, exist_ok=False)
    report = {'group': a.group, 'verify_only': a.verify_only, 'downloads': []}
    if a.group in ['graph', 'base', 'native-index']:
        combined = hashlib.sha256()
        parts = record['parts'] if a.group == 'graph' else [record]
        output = None if a.verify_only else (a.out / ({'graph': 'graph.u32.partial', 'base': 'base10m.f32.partial', 'native-index': 'native_mips16.idx.partial'}[a.group]))
        stream = output.open('xb') if output else None
        try:
            for part in parts:
                report['downloads'].append(transfer(part, stream, combined, ranged=a.group == 'base'))
        finally:
            if stream:
                stream.close()
        if combined.hexdigest() != record['sha256']:
            raise ValueError('combined data SHA256 mismatch')
        if output:
            output.rename(output.with_suffix(''))
        report['combined_sha256'] = combined.hexdigest()
    else:
        archive = None if a.verify_only else a.out / record['name']
        if archive:
            with archive.open('xb') as f:
                report['downloads'].append(transfer(record, f))
        else:
            report['downloads'].append(transfer(record))
        if archive:
            expected = {x['path']: x for x in record['members']}; seen = set()
            with tarfile.open(archive, 'r|gz') as tf:
                for member in tf:
                    path = PurePosixPath(member.name)
                    if (not member.isfile() or path.is_absolute() or '..' in path.parts
                            or member.name in seen or member.name not in expected):
                        raise ValueError(f'unexpected member: {member.name}')
                    item = expected[member.name]
                    if member.size != item['bytes']:
                        raise ValueError('member size mismatch')
                    dest = a.out / 'files' / member.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    h = hashlib.sha256()
                    with tf.extractfile(member) as src, dest.open('xb') as dst:
                        for block in iter(lambda: src.read(1048576), b''):
                            h.update(block); dst.write(block)
                    if h.hexdigest() != item['sha256']:
                        raise ValueError(f'member hash mismatch: {member.name}')
                    seen.add(member.name)
            if seen != set(expected):
                raise ValueError('missing archive members')
            report['verified_members'] = len(seen)
    report['verified'] = True
    if a.out and not a.verify_only:
        (a.out / 'VERIFIED.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
