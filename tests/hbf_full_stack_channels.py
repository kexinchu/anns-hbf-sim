"""Exercise a 16-die stack through selectable host-channel and staging topologies."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


PAGE = 4096
APERTURE = 524288


def run(server, root, channels, frames):
    dies = 16 // channels
    stride = channels * dies * 16
    # Begin at the final *user* block row, in bank 15 of every die.
    row = APERTURE // (stride * 256) - 1
    first = [row * stride * 256 + (die * 16 + 15) * channels + ch
             for ch in range(channels) for die in range(dies)]
    second = [p + stride for p in first]
    pages = sorted(first + second)
    trace, image, payload, profile = [root / name for name in ('trace', 'pages', 'bytes', 'thermal')]
    image.write_text(''.join(f'{p}\n' for p in pages))
    sector = {p: hashlib.sha512(f'{p}'.encode()).digest() for p in pages}
    payload.write_bytes(b''.join(sector[p] * 64 for p in pages))
    heights = [die * channels + ch for ch in range(channels) for die in range(dies)]
    profile.write_text('layers 16 ambient_mC 45000 capacity_nJ_per_K 300000000 '
                       'vertical_uW_per_K 500000 sink_uW_per_K 500000 sample_ps 500000 '
                       'sense_pJ 262144 program_pJ 4915200 erase_pJ 131000000 lane_layers '
                       + ' '.join(map(str, heights)) + ' layer_power_uW' + ' 0'*16)
    args = [server, str(image), '--ftl', '4', str(dies), '1', '2720000', '20000000',
            '100000000', '3', '--ocp-single-stack', '--host-channels', str(channels),
            '--frames', str(frames), '--pool', '1', '--disturb-headroom',
            '--retention', '86400000000000000', '85000', '1040', '--thermal-profile', str(profile)]
    def read(ids):
        return f'READ rolling {len(ids)} ' + ' '.join(f'{p * PAGE} 64' for p in ids)
    commands = [*(f'MAP {p}' for p in second), read(first), read(second), 'DRAIN',
                *(f'MAP {p}' for p in second), read(first), 'DRAIN', 'POOL', 'FTL', 'RD-PHYS',
                *(f'THERM {i}' for i in range(16)), 'QUIT']
    env = dict(os.environ, HBF_FTL_TRACE=str(trace), HBF_PAYLOAD_IMAGE=str(payload))
    proc = subprocess.run(args, input='\n'.join(commands)+'\n', text=True, capture_output=True,
                          timeout=45, env=env)
    assert proc.returncode == 0, proc.stderr
    output = [line.split() for line in proc.stdout.splitlines()]
    def numbers(tag):
        return [tuple(map(int, line[1:])) for line in output if line[0] == tag]
    assert numbers('READY') == [(frames,)]
    maps = numbers('MAP')
    for i, p in enumerate(second):
        ch, die = divmod(i, dies)
        assert maps[i] == (p, 0, ch, die, 15, row, 1)
        assert maps[16 + i] == (p, 1, ch, die, 0, row + 1, 1)
    returned = Counter()
    for line in output:
        if line[0] == 'PAGE':
            p, off = divmod(int(line[1]), PAGE)
            assert off == 0 and int(line[2]) == 64 and bytes.fromhex(line[4]) == sector[p]
            returned[p] += 1
    assert returned == Counter(first + second + first)
    assert numbers('POOL') == [(16, 16, 0, 16, 2048, 2304, 240)]
    ftl, = numbers('FTL')
    assert ftl[:4] == (16, 32, 32, 16) and ftl[-1] == 0
    rd, = numbers('RD-PHYS')
    assert rd[0] + rd[1] == rd[2] and rd[1] == ftl[4] and rd[3] <= 4 and rd[-2:] == (0, 0)
    events = [line.split() for line in trace.read_text().splitlines()]
    counts = Counter()
    for event in events:
        if event[0] == 'NAND' and event[1] in ('sense-issue', 'program-issue', 'erase-issue'):
            ch, die = map(int, event[4:6])
            counts[heights[ch * dies + die], event[1]] += 1
    thermal_rows = [line for line in output if line[0] == 'THERM']
    for line in thermal_rows:
        h = int(line[1])
        senses, programs, erases = map(int, line[4:])
        assert (senses, programs, erases) == tuple(counts[h, op] for op in
                                                    ('sense-issue', 'program-issue', 'erase-issue'))
        assert (programs, erases) == (2, 1)
    assert {int(line[1]) for line in thermal_rows} == set(range(16))
    reads = numbers('READ')
    assert all(record[-1] == min(frames, 16) for record in reads)
    cores = Counter((int(e[1]), int(e[2])) for e in events if e[0] == 'CORE')
    assert set(cores) == {(ch, 0) for ch in range(channels)}
    return dict(channels=channels, dies_per_channel=dies, frames=frames, read_phase_end_ps=[r[0] for r in reads],
                first_phase_frame_peak=reads[0][-1], core_transfers=[cores[ch, 0] for ch in range(channels)],
                payload_responses=sum(returned.values()), ftl=ftl, physical=rd, inventory=numbers('POOL')[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('server', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    server = str(args.server.resolve())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        results = [run(server, root, ch, frames) for ch, frames in ((4,16),(8,16),(16,16),(16,8),(16,1))]
        # The archive's last address is still available at every host width.
        image = root / 'boundary.pages'
        image.write_text(f'{APERTURE-1}\n')
        for c in (1,2,4,8,16):
            cmd = [server, str(image), '--ftl','0','1','1','2720000','20000000','100000000','3',
                   '--host-channels',str(c),'--ocp-single-stack']
            result = subprocess.run(cmd, input=f'MAP {APERTURE-1}\nQUIT\n', capture_output=True, text=True, timeout=30)
            assert result.returncode == 0, result.stderr
            row = APERTURE // (c * 16 * 256) - 1
            assert f'MAP {APERTURE-1} 0 {c-1} 0 15 {row} 255' in result.stdout.splitlines()
        for extra, grade in [(['--host-channels','3'],3), (['--host-channels','0'],3),
                             (['--host-channels','16'],1), (['--frames','0'],3),
                             (['--frames','255','--host-channels','16'],3)]:
            cmd = [server, str(image), '--ftl','0','1','1','2720000','20000000','100000000',str(grade),
                   '--ocp-single-stack', *extra]
            rejected = subprocess.run(cmd, input='QUIT\n', capture_output=True, text=True, timeout=15)
            assert rejected.returncode != 0 and 'READY' not in rejected.stdout
    if args.json:
        args.json.write_text(json.dumps(dict(server_sha256=hashlib.sha256(Path(server).read_bytes()).hexdigest(),
                                              grade=3, user_pages=APERTURE, results=results), indent=2)+'\n')
    print('PASS same-die migration, physical counters, host frame limit, byte returns and address-range boundaries')


if __name__ == '__main__':
    main()
