"""SOURCE ONLY single-attempt physical6B GPU parity watchdog; no timing job."""
import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

R = Path('/home/kexin/ivf-shared-layout-2026-11-18')
D = R / 'resident6/native_geometry6b_parity_watchdog_v1'
OUT = R / 'resident6/native_geometry6b_parity_v1'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def atomic(p, x):
    tmp = p.with_suffix('.tmp')
    with tmp.open('x') as f:
        json.dump(x, f, indent=2); f.flush(); os.fsync(f.fileno())
    tmp.replace(p)
    fd = os.open(p.parent, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--freeze', type=Path, required=True); args = ap.parse_args()
    assert socket.gethostname() == 'kexin-server'
    F = json.loads(args.freeze.read_text()); fh = sha(args.freeze)
    assert F['authorized_parity'] is True
    assert F['limits'] == dict(wall_seconds=3600, host_rss_bytes=12 * 1024 ** 3,
                               output_bytes=256 * 1024 ** 2, cpu_threads=1, gpu_devices=1)
    for n, h in F['source_sha256'].items(): assert sha(R / n) == h
    assert not D.exists() and not OUT.exists(); D.mkdir()
    child = None; reason = None; detail = None; start = time.monotonic(); peak = 0
    def stop(signum, frame): raise RuntimeError('watchdog signal ' + str(signum))
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sig, stop)
    try:
        mem = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        assert mem >= 14 * 1024 ** 3, 'insufficient available host memory'
        env = os.environ.copy(); env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='0')
        with (D / 'stdout.log').open('x') as log:
            child = subprocess.Popen([sys.executable, '-u', str(R / 'native_geometry6b_parity.py'), '--freeze', str(args.freeze.resolve())],
                                     stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            atomic(D / 'process.json', dict(pid=child.pid, pgid=child.pid, freeze_sha256=fh, limits=F['limits'], mem_available_bytes=mem))
            while child.poll() is None:
                assert time.monotonic() - start < 3600, 'wall cap'
                try:
                    lines = Path('/proc/' + str(child.pid) + '/status').read_text().splitlines()
                    rss = next((int(x.split()[1]) * 1024 for x in lines if x.startswith('VmRSS:')), 0)
                    peak = max(peak, rss); assert rss <= 12 * 1024 ** 3, 'host RSS cap'
                except FileNotFoundError: pass
                if OUT.exists(): assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) <= 256 * 1024 ** 2, 'artifact cap'
                time.sleep(.5)
            assert child.wait() == 0, 'worker failed'
        c = json.loads((OUT / 'complete.json').read_text())
        assert c['complete'] and c['freeze_sha256'] == fh and len(c['rows']) == 64
        assert [r['qid'] for r in c['rows']] == F['query_ids']
        assert all(all(r[k] for k in ('actual_gpu_candidates_exact', 'fullscore_permutation_exact', 'physical_raw_top10_exact')) for r in c['rows'])
        assert sha(args.freeze) == fh
        for n, h in F['source_sha256'].items(): assert sha(R / n) == h
    except BaseException:
        reason = 'parity incomplete'; detail = traceback.format_exc()
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sig, signal.SIG_IGN)
        if child is not None and child.poll() is None:
            try: os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError: pass
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try: os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                child.wait()
        terminal = dict(complete=reason is None, reason=reason, traceback=detail,
                        returncode=None if child is None else child.returncode, freeze_sha256=fh,
                        elapsed_seconds=time.monotonic() - start, peak_host_rss_bytes=peak,
                        complete_sha256=sha(OUT / 'complete.json') if (OUT / 'complete.json').exists() else None,
                        scope='Functional parity only; elapsed time is watchdog wall, not serving latency')
        atomic(D / 'terminal.json', terminal)
    if reason is not None: raise SystemExit(1)


if __name__ == '__main__': main()
