"""Archive one immutable E032 prefix replay on the detailed EventLab binary."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import resource
import shlex
import shutil
import struct
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
WIRE = ROOT / 'experiments/E032_ocp-bank-submit/results/scores-bounded-001/raw/commands.bin'
LOCK = '/tmp/anns-hbf-e031-cpu.lock'


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_window(n):
    digest = json.loads((ROOT/'docs/research/hbf-accuracy-20261223/derived.json').read_text())['E032']['sha256']
    if sha(WIRE) != digest:
        raise ValueError('E032 SHA-256 mismatch')
    with WIRE.open('rb') as stream:
        data = stream.read(n * 8)
    trace = [(a // 64 * 16 + (b & 15), a % 64, (b >> 4) * 16)
             for a, b in struct.iter_unpack('<II', data)]
    if len(trace) != n or sorted(set(p for p, _, _ in trace)) != [p for p, _, _ in trace]:
        raise ValueError('short, duplicate or unordered input')
    if any(a % 16 or not 0 < c <= 64 - a for p, a, c in trace):
        raise ValueError('invalid range')
    return trace, digest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_id')
    ap.add_argument('mode', choices=['burst', 'split'])
    ap.add_argument('count', type=int)
    ap.add_argument('mocs', type=int, choices=[256, 1024, 16384])
    ap.add_argument('--binary', type=Path, default=ROOT/'build/e036/hbf_detailed_read')
    ap.add_argument('--timeout', type=int, choices=[240,420], default=240,
                    help='Host wall-clock timeout in seconds, independent of simulated time')
    opt = ap.parse_args()
    if not re.fullmatch('window-[a-z0-9-]{1,60}', opt.run_id) or not 1 <= opt.count <= 20000:
        ap.error('expected unused window-... and 1 to 20000 rows')
    binary = opt.binary.resolve(strict=True)
    os.chdir(ROOT)
    trace, digest = read_window(opt.count)
    with open(LOCK, 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        out = EXP/'results'/opt.run_id
        out.mkdir()
        raw = out/'raw'
        raw.mkdir()
        profile = dict(mode=opt.mode, channels=16, dies=4, banks=16, cores=1, tr_ps=20000000,
                       core_bytes_ns=16, burst_cap=1, qd=opt.count, mocs_supported=16384,
                       mocs=opt.mocs, egress_entries=8, egress_bytes=32768)
        (raw/'config.json').write_text(json.dumps(profile, indent=2)+'\n')
        (raw/'input.tsv').write_text(''.join(f'{p}\t{a}\t{c}\n' for p, a, c in trace))
        exe = raw/'hbf_detailed_read'
        shutil.copy2(binary, exe)
        argv = [str(exe)]
        for key, value in profile.items():
            argv += ['--' + key.replace('_','-'), str(value)]
        files = [ROOT/'CMakeLists.txt', ROOT/'src/hbf_detailed_read.cpp', Path(__file__).resolve(),
                 ROOT/'scripts/prepare_eventlab.py', *sorted((ROOT/'scripts').glob('*_overlay.py'))]
        with tarfile.open(raw/'source.tar.gz', 'x:gz') as tar:
            for file in files:
                tar.add(file, arcname=file.relative_to(ROOT))
        versions = {str(f.relative_to(ROOT)): sha(f) for f in files}
        for name, path in [('git',ROOT), ('EventLab',ROOT/'vendor/EventLab')]:
            versions[name] = subprocess.check_output(['git','rev-parse','HEAD'], cwd=path, text=True).strip()
        versions['binary_sha256'] = sha(exe)
        meta = dict(run_id=opt.run_id, experiment_id='E036', created_at=now(), started_at=now(),
                    working_directory=str(ROOT), command=shlex.join([sys.executable, *sys.argv]),
                    executable_argv=argv, status='running', raw_paths=[], source_versions=versions,
                    config_paths=[str((raw/'config.json').relative_to(ROOT))],
                    dataset=dict(source=str(WIRE.relative_to(ROOT)), sha256=digest, prefix=opt.count,
                                 tsv_sha256=sha(raw/'input.tsv')),
                    environment=dict(system=platform.platform(), python=platform.python_version(), gpu=False,
                                     cpu_lock=LOCK, cpus=sorted(os.sched_getaffinity(0)), limit_seconds=opt.timeout,
                                     processor=platform.processor(), limit_address_space_GiB=4))
        (out/'run.json').write_text(json.dumps(meta, indent=2)+'\n')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        def limit():
            resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
        with (raw/'input.tsv').open('rb') as source, (raw/'stderr.txt').open('xb') as err, \
                (raw/'events.jsonl.gz').open('xb') as events:
            sim = subprocess.Popen(argv, stdin=source, stdout=subprocess.PIPE, stderr=err, env=env, preexec_fn=limit)
            pack = subprocess.Popen(['gzip','-1','-n'], stdin=sim.stdout, stdout=events)
            sim.stdout.close()
            try:
                code = sim.wait(timeout=opt.timeout)
            except subprocess.TimeoutExpired:
                sim.kill()
                sim.wait()
                code = 124
            pack_rc = pack.wait()
            code = code or pack_rc
        note = 'Deterministic read-only prefix. Initialization excluded. See pressure/audit.py for checks.'
        if code:
            note = 'Timeout' if code == 124 else 'Simulator or gzip error. See raw/stderr.txt.'
        meta.update(status='failed' if code else 'completed', exit_code=code, finished_at=now(), notes=note,
                    peak_child_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                    # Keep empty stderr and its hash, but list only nonempty evidence files.
                    raw_paths=sorted(str(p.relative_to(ROOT)) for p in raw.iterdir() if p.stat().st_size),
                    raw_sha256={p.name: sha(p) for p in sorted(raw.iterdir())})
        (out/'run.json').write_text(json.dumps(meta, indent=2)+'\n')
        print(opt.run_id, meta['status'], meta['peak_child_rss_KiB'], meta['finished_at'])
        return code


if __name__ == '__main__':
    sys.exit(main())
