"""Check fingerprints before and after running the CUDA ACK audit on E039 results."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from reference import HERE, ROOT, sha

RESULTS = HERE.parent/'results'


def receipt(rid, deadline):
    meta = RESULTS / rid / 'run.json'
    while True:
        record = json.loads(meta.read_text()) if meta.exists() else {}
        if record.get('status') == 'completed':
            assert record['run_id']==rid and record['exit_code']==0
            return record
        if record.get('status') == 'failed' or time.monotonic() >= deadline:
            raise RuntimeError(f'run not available {rid} {record.get("status")}')
        time.sleep(5)


def run(out, rid, deadline):
    record = receipt(rid, deadline)
    raw = RESULTS/rid/'raw'
    device = HERE/('stable-001' if rid.startswith('stable-') else 'device-001')
    digest = json.loads((device/'summary.json').read_text())['outputs']
    def verified(p):
        value = sha(p)
        assert value == record['raw_sha256'][str(p.relative_to(ROOT))]
        return value
    cases = [[], []]
    if rid.startswith('live-'):
        live = json.loads((raw/'live.json').read_text())
        verified(raw/'live.json')
        rep = int(live['rep'])
        assert live['ctrl'][:3]==[11559448,11559448,0]
        # The original live controller predates the explicit frozen flag.
        # Resolve its recorded input fingerprint, never infer from run ID.
        production = HERE/'device-001/production.npz'
        with_ties = HERE/'reference-001/inputs.npz'
        stable = live['input_sha256'] == sha(production)
        assert live.get('frozen', not stable) is (not stable)
        assert live['input_sha256'] == sha(production if stable else with_ties)
        device = HERE/('stable-001' if stable else 'device-001')
        digest = json.loads((device/'summary.json').read_text())['outputs']
        assert verified(raw/'consumed.bin') == digest[f'commands{rep}.bin'] == live['expected_sq_sha256']
        if (raw/'payload.json').exists():
            verified(raw/'payload.json')
            payload = json.loads((raw/'payload.json').read_text())
            assert payload['gpu_score_epochs'] == [31,32]
            assert payload['payload_bytes'] == 11559448*4096
            assert payload['device_pages'] == live['completions']
            assert payload['hits'] == 9742 and payload['ordered_keys'] == 10240
        cases[rep].append(raw)
    else:
        configs = ([(a, tr) for a in ('plane', 'bank') for tr in (2, 3, 4)]
                   if rid.startswith('matrix-') else [('plane', 2)])
        for rep in range(2):
            assert verified(raw/'input'/f'commands{rep}.bin') == digest[f'commands{rep}.bin']
            cases[rep].extend(raw/f'{a}-{tr}-r{rep}' for a, tr in configs)
    cmd = [sys.executable, '-B', str(HERE/'ack_check.py'), str(out), '--device', str(device)]
    for rep, paths in enumerate(cases):
        if paths:
            cmd += [f'--rep{rep}', *map(str, paths)]
        for path in paths:
            for name in ('ack.u32', 'groups.csv', 'stats.json'):
                verified(path/name)
            stats = json.loads((path/'stats.json').read_text())
            assert stats['drained'] and stats['gpu_sq'] and stats['cq_retired']==11559448
            assert stats['peak_qd']<=20000 and stats['peak_slots']<=2 and stats['peak_port']<=128
    subprocess.run(cmd, check=True)
    checks = json.loads((out/'checks.json').read_text())
    expected = {str(path) for runs in cases for path in runs}
    assert {r['case'] for r in checks} == expected and len(checks) == len(expected)
    for row in checks:
        path = Path(row['case'])
        assert not row['errors'] and row['ack_sha']==verified(path/'ack.u32')
        assert row['groups_sha']==verified(path/'groups.csv')
        assert row['sq_sha']==digest[f'commands{row["rep"]}.bin']
    print(rid, 'validated', len(checks), 'ordered streams', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rid')
    p.add_argument('out', type=Path)
    p.add_argument('--wait', type=float, default=0, help='seconds to wait for the controller result')
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError('run without -O')
    run(a.out, a.rid, time.monotonic()+a.wait)
