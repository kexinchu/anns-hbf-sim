"""Remote clean-window supervisor; never signals foreign processes."""
import json, os, pathlib, signal, socket, subprocess, time

P = pathlib.Path
assert socket.gethostname().split('.')[0] == 'cloudsys01'
root = P('/dev/shm/hbf-nav-budget2g-kec23008-20261203')
source = P('/home/kec23008/hbf-nav-budget2g-2026-12-03/native-bridge')
out = root / 'capacity1792-clean-window-001'
out.mkdir(exist_ok=False)

def record(kind, **fields):
    obj = dict(time=time.time(), kind=kind, **fields)
    with (out / 'watch.jsonl').open('a') as f:
        f.write(json.dumps(obj) + '\n')
    print(json.dumps(obj), flush=True)

def contexts():
    value = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    return [(x.split(',')[0].strip(), int(x.split(',')[1])) for x in value.splitlines() if x.strip()]

def cpu_snapshot():
    result = {}
    for path in P('/proc').glob('[0-9]*/stat'):
        try:
            text = path.read_text(); end = text.rfind(')'); fields = text[end+2:].split()
            result[int(path.parent.name)] = (int(fields[11])+int(fields[12]), text[text.find('(')+1:end])
        except (OSError, ValueError, IndexError):
            pass
    return result

def busy_cpu():
    first = cpu_snapshot(); begin = time.monotonic(); time.sleep(1)
    last = cpu_snapshot(); elapsed = time.monotonic()-begin; hz = os.sysconf('SC_CLK_TCK')
    return [dict(pid=pid, command=comm, cores=(ticks-first[pid][0])/hz/elapsed)
            for pid, (ticks, comm) in last.items() if pid in first and (ticks-first[pid][0])/hz/elapsed > 1.0]

while True:
    live = contexts()
    if live:
        record('waiting_foreign_context', contexts=live)
        time.sleep(600)
        continue
    record('begin_60_second_all_gpu_quiet_guard')
    quiet = True
    for _ in range(12):
        time.sleep(5)
        if contexts():
            quiet = False
            break
    heavy = busy_cpu() if quiet else []
    if not quiet or heavy:
        record('quiet_guard_rejected', contexts=contexts(), heavy_cpu=heavy)
        time.sleep(600)
        continue
    break

env = os.environ.copy()
packages = str(root / 'cuvs2610/lib/python3.13/site-packages')
env['CUDA_VISIBLE_DEVICES'] = '1'
env['LD_LIBRARY_PATH'] = ':'.join(packages+'/'+x+'/lib64' for x in ['libcuvs','librmm','libkvikio','rapids_logger']) + ':/usr/local/cuda/lib64'
command = ['python3', '-u', str(source / 'run_capacity1792.py'), 'test']
record('launch_frozen_sequence', command=command)
with (out/'sequence.log').open('w') as log:
    child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    foreign = None
    while child.poll() is None:
        time.sleep(2)
        live = contexts(); foreign = []
        for gpu, pid in live:
            try:
                owned = os.getpgid(pid) == child.pid
            except ProcessLookupError:
                continue
            if not owned:
                foreign.append((gpu,pid))
        if foreign:
            record('invalid_foreign_context_during_timing', contexts=foreign)
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            break
    code = child.wait()
result = dict(complete=code==0 and not foreign, returncode=code, foreign_contexts=foreign,
              sequence=str(root/'capacity1792-test-sequence-001'), finished=time.time())
(out/'complete.json').write_text(json.dumps(result, indent=2))
record('finished', **result)
raise SystemExit(0 if result['complete'] else 2)
