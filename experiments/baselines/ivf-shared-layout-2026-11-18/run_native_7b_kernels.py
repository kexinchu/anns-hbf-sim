"""Source-only single-attempt kernel-test watchdog; no CUDA address-space cap."""
import argparse, hashlib, json, os, signal, socket, subprocess, sys, time, traceback
from pathlib import Path
R = Path('/home/kexin/ivf-shared-layout-2026-11-18')
W = R / 'resident7/native_kernel_watchdog_v1'; D = R / 'resident7/native_kernel_parity_v1'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def group_rss(pgid):
    total = 0
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit(): continue
        try:
            fields = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) != pgid: continue
            total += next((int(x.split()[1]) * 1024 for x in (directory / 'status').read_text().splitlines() if x.startswith('VmRSS:')), 0)
        except (FileNotFoundError, ProcessLookupError, PermissionError): pass
    return total
def atomic(p, value):
    t = p.with_suffix('.tmp')
    with t.open('x') as f: json.dump(value, f, indent=2); f.flush(); os.fsync(f.fileno())
    t.replace(p)
    fd = os.open(p.parent, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--freeze', type=Path, required=True); args = ap.parse_args()
    assert socket.gethostname() == 'kexin-server'
    F = json.loads(args.freeze.read_text()); fh = sha(args.freeze)
    assert F['authorized_kernel_test'] is True
    assert F['limits'] == dict(wall_seconds=600, host_rss_bytes=4 * 1024 ** 3, cupy_pool_bytes=128 * 1024 ** 2, cpu_threads=1, gpu_devices=1)
    assert F['source_sha256'][Path(__file__).name] == sha(__file__)
    for n, h in F['source_sha256'].items(): assert sha(R / n) == h
    assert not W.exists() and not D.exists(); W.mkdir()
    child = None; reason = None; detail = None; peak = 0; started = time.monotonic()
    def interrupted(signum, frame): raise RuntimeError('signal ' + str(signum))
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sig, interrupted)
    try:
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='0')
        with (W / 'stdout.log').open('x') as log:
            child = subprocess.Popen([sys.executable, '-u', str(R / 'test_native_7b_kernels.py'), '--freeze', str(args.freeze.resolve())],
                                     stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            atomic(W / 'process.json', dict(pid=child.pid, pgid=child.pid, wrapper_pid=os.getpid(), freeze_sha256=fh, limits=F['limits']))
            while child.poll() is None:
                assert time.monotonic() - started < 600, 'wall cap'
                rss = group_rss(child.pid)
                peak = max(peak, rss); assert rss <= 4 * 1024 ** 3, 'process-group RSS cap'
                assert sum(p.stat().st_size for folder in (W, D) if folder.exists() for p in folder.rglob('*') if p.is_file()) <= 16 * 1024 ** 2, 'artifact cap'
                time.sleep(.25)
            assert child.wait() == 0, 'worker failed'
        result = json.loads((D / 'complete.json').read_text())
        assert result['complete'] and result['freeze_sha256'] == fh and result['ties_exact'] and len(result['rows']) == 9
        assert all(all(r[k] for k in ('bitwise_adc', 'tile_slices_exact', 'topR_20k_30k_50k_exact')) for r in result['rows'])
        assert result['cupy_pool_reserved_bytes'] <= 128 * 1024 ** 2
        assert sha(args.freeze) == fh
        for n, h in F['source_sha256'].items(): assert sha(R / n) == h
    except BaseException:
        reason = 'incomplete'; detail = traceback.format_exc()
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sig, signal.SIG_IGN)
        if child is not None:
            # Kill the whole session group even if the worker has just exited;
            # a compiler subprocess must not survive a failed attempt.
            if reason is not None:
                try: os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError: pass
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired: pass
            if reason is not None:
                try: os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                child.wait()
        terminal = dict(complete=reason is None, reason=reason, traceback=detail, freeze_sha256=fh,
                        returncode=None if child is None else child.returncode, elapsed_seconds=time.monotonic() - started, peak_host_rss_bytes=peak,
                        result_sha256=sha(D / 'complete.json') if (D / 'complete.json').exists() else None,
                        scope='Small7B kernel test only; pool cap excludes driver/JIT context, no corpus residency/quality/timing')
        atomic(W / 'terminal.json', terminal)
    if reason is not None: raise SystemExit(1)
    atomic(W / 'certificate.json', dict(complete=True, freeze_sha256=fh, source_sha256=F['source_sha256'],
        result_sha256=terminal['result_sha256'], terminal_sha256=sha(W / 'terminal.json'), scope=terminal['scope']))

if __name__ == '__main__': main()
