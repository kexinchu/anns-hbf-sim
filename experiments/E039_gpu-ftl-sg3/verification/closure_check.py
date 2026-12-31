"""Cross-check the portable payload package with T143 records and local raw files."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from runpy import run_path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from ledger import H, ROOT, digest


def main(path):
    blob = path.read_bytes()
    local = H.parent / 'code/closure.py'
    with ZipFile(BytesIO(blob)) as z:
        names = z.namelist()
        assert len(names) == len(set(names)) and z.testzip() is None
        assert str(local.relative_to(ROOT)) in names
        for name in names:
            source = (ROOT / name).resolve()
            assert source.is_relative_to(ROOT / 'experiments')
            assert sha256(z.read(name)).hexdigest() == digest(source), name
        cases = []
        for rid in ('live-005', 'live-004', 'live-006'):
            run = (H.parent / 'results' / rid).relative_to(ROOT)
            report = json.loads((H / (rid + '.json')).read_text())
            assert sha256(z.read(str(run / 'run.json'))).hexdigest() == report['manifest_sha256']
            def read(name):
                return z.read(str(run / 'raw' / name))
            data = json.loads(read('live.json'))
            values = json.loads(read('stats.json'))
            assert data['rep'] == report['audited']['rep']
            assert json.loads(read('payload.json')) == report['payload']
            assert json.loads(read('media.json'))['image']['bytes'] == 38_400_000_000
            assert values['wall_ticks'] == report['audited']['ticks']
            keys = np.load(BytesIO(read('keys.npy')), allow_pickle=False)
            assert keys.shape == (16, 64, 10) and keys.dtype == '<u8'
            assert sha256(keys.tobytes()).hexdigest() == report['payload']['ordered_sha256']
            assert np.diff(data['starts']).tolist() == data['completions']
            assert data['starts'][0] == 0 and len(data['starts']) == 33
            cases.append(dict(run=rid, ticks=values['wall_ticks'], qps=report['audited']['qps']))
        # Exercise the reviewed first-party verifier in memory. Never modify
        # the original, and do not execute files extracted from the archive.
        verify = run_path(str(local))['verify']
        with redirect_stdout(StringIO()):
            verify(blob)
        rejected = []
        for name in ('groups.csv', 'keys.npy', 'live.json', 'media.json'):
            copy = BytesIO()
            key = str(run / 'raw' / name)
            with ZipFile(copy, 'w', ZIP_DEFLATED) as altered:
                for member in names:
                    if name == 'media.json' and key == member:
                        continue
                    altered.writestr(member, z.read(member) + (b'\n' if key == member else b''))
            try:
                with redirect_stdout(StringIO()):
                    verify(copy.getvalue())
            except (AssertionError, KeyError):
                rejected.append(('missing ' if name == 'media.json' else 'changed ') + name)
            else:
                raise AssertionError(f'Accepted an altered {name}')
    print(json.dumps(dict(archive_sha256=sha256(blob).hexdigest(), members=len(names),
                          cases=cases, rejected=rejected), indent=2))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('requires assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    main(parser.parse_args().archive.resolve())
