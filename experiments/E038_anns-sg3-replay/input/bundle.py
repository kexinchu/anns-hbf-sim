"""Pack or restore the frozen E038 run, including its immutable provenance."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from export import C, CFG, E, FIELDS, G, HERE, expand, fingerprint, read, sha

RUN = 'input-001'
REGISTERED = Path('experiments/E038_anns-sg3-replay/results') / RUN
PACK = HERE / f'{RUN}.zip'
MANIFEST = HERE / f'{RUN}.json'
STORED = ('run.json', 'raw/sq.npz', 'raw/fees.csv', 'raw/source_hashes.json',
          'raw/baseline.json', 'raw/batches.json')
EXPANDED = tuple(f'raw/{name}{rep}.u32' for rep in range(2) for name in ('pages', 'dest'))


def verify(directory):
    run = json.loads((directory / 'run.json').read_bytes())
    assert run['run_id'] == RUN and run['status'] == 'completed' and run['exit_code'] == 0
    assert run['source_versions']['contract'] == sha(CFG)
    checks = {str(Path(path).relative_to(REGISTERED)): digest
              for path, digest in run['raw_sha256'].items()}
    assert set(checks) == set((*STORED[1:], *EXPANDED))
    for filename, expected in checks.items():
        if sha(directory / filename) != expected:
            raise ValueError(f'Unexpected content in {filename}')
    return {'run.json': sha(directory / 'run.json'), **checks}


def pack():
    src = E / 'results' / RUN
    digests = verify(src)
    with ZipFile(PACK, 'x') as z:
        for name in STORED:
            z.writestr(ZipInfo(name), (src / name).read_bytes(), compress_type=ZIP_DEFLATED)
    with MANIFEST.open('x') as f:
        json.dump(dict(archive=PACK.name, sha256=sha(PACK), files=digests), f, indent=2)
        f.write('\n')


def rebuild(raw):
    batches = json.loads((raw / 'batches.json').read_bytes())
    fees = read(raw / 'fees.csv')
    assert len(batches) == 32 and len(fees) == 64 and list(fees[0]) == FIELDS
    with np.load(raw / 'sq.npz', allow_pickle=False) as sq:
        assert len(sq.files) == 64
        for rep in range(2):
            with (raw / f'pages{rep}.u32').open('xb') as pf, (raw / f'dest{rep}.u32').open('xb') as df:
                for k in range(16):
                    b = 16 * rep + k
                    row = batches[b]
                    assert (row['rep'], row['batch']) == (rep, k)
                    parts = [sq[f'sq-{b:02}-{j}'] for j in range(2)]
                    for j, part in enumerate(parts):
                        r = {key: int(value) for key, value in fees[2*b+j].items()}
                        assert (r['rep'], r['batch'], r['group']) == (rep, k, j)
                        assert r['pages'] == int(part[:, 1].sum()) == min(G, row['pages'] - j*G)
                        assert (r['front_ticks'] > 0 if j == 0 else r['front_ticks'] == 0)
                        assert r['busy_ticks'] >= r['free_ticks'] > 0 and min(r.values()) >= 0
                    merged = np.concatenate(parts)
                    page, dest = expand(merged)
                    assert fingerprint(merged) == row['sq_sha']
                    assert fingerprint(page) == row['page_sha']
                    assert fingerprint(dest) == row['destination_sha']
                    assert np.array_equal(np.sort(dest), np.arange(row['pages']))
                    page.tofile(pf)
                    dest.tofile(df)
            assert sha(raw / f'pages{rep}.u32') == C['order_sha256'][rep]


def restore(output):
    manifest = json.loads(MANIFEST.read_bytes())
    assert manifest['archive'] == PACK.name and manifest['sha256'] == sha(PACK)
    with ZipFile(PACK) as z:
        assert tuple(z.namelist()) == STORED
        output.mkdir(parents=True, exist_ok=False)
        (output / 'raw').mkdir()
        for name in STORED:
            with (output / name).open('xb') as f:
                f.write(z.read(name))
    rebuild(output / 'raw')
    assert verify(output) == manifest['files']
    print(f'All 10 files verified in {output}')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Use Python without -O so all audit checks run.')
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True, dest='action')
    sub.add_parser('pack')
    sub.add_parser('restore').add_argument('output', type=Path)
    args = cli.parse_args()
    if args.action == 'pack':
        pack()
    else:
        restore(args.output)
