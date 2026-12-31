"""Pack or verify GPU/virtual-media receipts without running CUDA or loading vectors."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
OLD = Path('experiments/E038_anns-sg3-replay/results')
EXP = Path('experiments/E039_gpu-ftl-sg3')
RUNS = EXP / 'results'
CASES = (('live-005', 0, False), ('live-004', 1, False), ('live-006', 0, True))
PAGES = 11_559_448


def sha(data):
    return hashlib.sha256(data).hexdigest()


def collect():
    files = {OLD / 'input-001/run.json', EXP / 'code/closure.py'}
    for rid, rep, stable in CASES:
        run = RUNS / rid
        ref = RUNS / 'stable-001' if stable else OLD / 'matrix-001'
        files.update([run / 'run.json', ref / 'run.json',
                      EXP / 'gpu' / ('stable-001' if stable else 'device-001') / 'summary.json'])
        for name in ('stats.json', 'groups.csv'):
            files.add(ref / 'raw' / f'plane-2-r{rep}' / name)
        for name in ('stats.json', 'groups.csv', 'live.json', 'payload.json', 'keys.npy', 'media.json'):
            files.add(run / 'raw' / name)
    buf = io.BytesIO()
    with ZipFile(buf, 'w', ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.writestr(str(path), (ROOT / path).read_bytes())
    return buf.getvalue()


def verify(blob):
    answers = set()
    media = set()
    with ZipFile(io.BytesIO(blob)) as z:
        assert len(z.namelist()) == len(set(z.namelist()))

        def read(p):
            return z.read(str(p))

        def manifest(p):
            m = json.loads(read(p / 'run.json'))
            assert m['status'] == 'completed' and m['exit_code'] == 0 and m['run_id'] == p.name
            return m['raw_sha256']

        for rid, rep, stable in CASES:
            run = RUNS / rid
            ref = RUNS / 'stable-001' if stable else OLD / 'matrix-001'
            prev = ref / 'raw' / f'plane-2-r{rep}'
            base = run / 'raw'
            raw, prior = manifest(run), manifest(ref)
            gpu = json.loads(read(EXP / 'gpu' / ('stable-001' if stable else 'device-001') / 'summary.json'))
            assert gpu['status'] == 'completed'
            for folder, hashes in ((base, raw), (prev, prior)):
                for key in z.namelist():
                    if Path(key).parent == folder:
                        assert sha(read(key)) == hashes[key], key
            receipt = json.loads(read(base / 'live.json'))
            stats = json.loads(read(base / 'stats.json'))
            pay = json.loads(read(base / 'payload.json'))
            image = json.loads(read(base / 'media.json'))['image']
            assert image['bytes'] == 38_400_000_000 and image['canonical_rows'] == 30_000_000
            media.add((image['rows_sha256'], image['ranges_sha256'],
                       image['primary_region_sha256'], image['secondary_region_sha256']))
            earlier = json.loads(read(prev / 'stats.json'))
            assert receipt['rep'] == rep and receipt.get('frozen', True) is (not stable)
            assert receipt['input_sha256'] == gpu['inputs_sha']
            assert receipt['expected_sq_sha256'] == gpu['outputs'][f'commands{rep}.bin'] == raw[str(base / 'consumed.bin')]
            assert receipt['cuda_graph_launches'] == 1 and receipt['error'] == receipt['controller'] == 0
            assert receipt['ctrl'] == [PAGES, PAGES, 0, 0, 31, 32, 31, 32, 32, 31, 32]
            if stable:
                assert earlier.pop('live_bridge') is False and set(stats) == set(earlier) | {'live_bridge'}
                for name in ('ack.u32', 'bells.csv'):
                    assert raw[str(base / name)] == prior[str(prev / name)]
                fees = prior[str(ref / 'raw/input/fees.csv')]
            else:
                fees = manifest(OLD / 'input-001')[str(OLD / 'input-001/raw/fees.csv')]
            assert receipt['fees_sha256'] == fees
            assert stats['live_bridge'] and stats['drained'] and earlier.items() <= stats.items()
            assert read(base / 'groups.csv') == read(prev / 'groups.csv')
            rows = list(csv.DictReader(io.StringIO(read(base / 'groups.csv').decode())))
            assert len(rows) == 32 and int(rows[-1]['end']) == stats['wall_ticks']
            assert [int(r['pages']) for r in rows] == pay['device_pages'] == receipt['completions']
            starts = receipt['starts']
            assert len(starts) == 33 and starts[0] == 0 and starts[-1] == PAGES
            assert [b - a for a, b in zip(starts[:-1], starts[1:], strict=True)] == receipt['completions']
            assert sum(pay['device_pages']) == stats['cq_retired'] == stats['delivered'] == PAGES
            assert pay['gpu_score_epochs'] == [31, 32] and pay['peak_bytes'] <= 7 * 2**30
            assert pay['slots_bytes'] == 4 * 2**30 and pay['host_ring_bytes'] == 20_000 * 4096
            assert pay['payload_bytes'] == PAGES * 4096 and pay['ordered_keys'] == 10_240 and pay['hits'] == 9742
            answers.add(sha(read(base / 'keys.npy')))
            print(rid, 'rep', rep, 'ticks', stats['wall_ticks'], 'QPS', round(1024 * 3e12 / stats['wall_ticks'], 2),
                  'sampled GPU bytes', pay['peak_bytes'])
    assert len(answers) == len(media) == 1
    print('Identical ordered key files. Archive SHA-256', sha(blob))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('file', type=Path)
    cli.add_argument('--pack', action='store_true', help='requires local raw runs and a new destination')
    args = cli.parse_args()
    data = collect() if args.pack else args.file.read_bytes()
    verify(data)
    if args.pack:
        with args.file.open('xb') as f:
            f.write(data)
