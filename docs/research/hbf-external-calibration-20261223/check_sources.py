"""Read pinned public tabular data only. Verify publisher digests, summarize known controls."""
import csv
import hashlib
import io
import json
from urllib.request import urlopen

REV = '4aa3cf469a154e4fe7ba02737a98d58eb419081a'
BASE = f'https://raw.githubusercontent.com/jager197/accel-sim-hbf/{REV}/artifact/reference/'
ROWS = dict(external_summary=8, media_saturation=9, gain_summary=12, hotspots=36,
            placement_cases=24, replay_summary=24)


def read_file(name):
    with urlopen(BASE + name, timeout=30) as stream:
        return stream.read()


def main():
    manifest_bytes = read_file('manifest.json')
    manifest = json.loads(manifest_bytes)
    result = dict(source=BASE, manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), files={})
    tables = {}
    for key, count in ROWS.items():
        name = key + '.csv'
        data = read_file(name)
        sha = hashlib.sha256(data).hexdigest()
        assert sha == manifest[name]['sha256'], name
        rows = list(csv.DictReader(io.StringIO(data.decode())))
        assert len(rows) == count, name
        tables[key] = rows
        result['files'][name] = dict(sha256=sha, rows=count)

    spans = {}
    for r in tables['external_summary']:
        assert (int(r['requests']), int(r['payload_bytes'])) == (64, 64*4096)
        spans[r['name']] = [float(r[f'{system}_span_ns']) for system in ('hbf', 'mqsim')]
    delta = {}
    for channels in (1, 4):
        for arrival in ('burst', 'isolated'):
            names = [f'c{channels}_t{t}_{arrival}' for t in (1, 15)]
            diffs = [round(b-a, 3) for a, b in zip(*(spans[n] for n in names), strict=True)]
            expected = 14000 * (64//channels if arrival == 'burst' else 1)
            assert max(abs(v-expected) for v in diffs) <= 0.001
            delta[f'c{channels}_{arrival}'] = diffs
    result['t15_minus_t1_ns_HBFSim_MQSim'] = delta
    result['media_16ch_array_GBps'] = {
        r['name']: round(float(r['array_bandwidth_gbs']), 6)
        for r in tables['media_saturation'] if r['channels'] == '16'}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
