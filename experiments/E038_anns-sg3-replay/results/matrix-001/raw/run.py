"""Run two complete frozen passes per SG3 scenario under the project CPU reservation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import traceback

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[1]
INPUT = E/'results/input-001'
LOCK = '/tmp/anns-hbf-e031-cpu.lock'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rel(path):
    return str(path.relative_to(ROOT))


def launch(raw, tr, strict, rep):
    name = f'{"bank" if strict else "plane"}-{tr}-r{rep}'
    folder = raw/name
    folder.mkdir()
    cmd = [str(raw/'anns_sg3_replay'), str(INPUT/'raw'), str(rep), str(tr), str(strict), str(folder)]
    started = now()
    r = subprocess.run(cmd, capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
    receipt = dict(command=cmd, started=started, finished=now(), returncode=r.returncode,
                   stdout=r.stdout, stderr=r.stderr)
    (folder/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    if r.returncode:
        raise RuntimeError(receipt)
    s = json.loads((folder/'stats.json').read_text())
    assert (s['rep'],s['tr_us'],s['strict'],s['prefix']) == (rep,tr,strict,0)
    assert s['pages'] == s['delivered'] == s['senses']+s['cache_hits'] == 11559448
    assert s['drained'] and s['peak_slots'] == 2 and s['peak_qd'] <= 20000
    assert s['peak_port'] <= 128 and s['peak_accepted'] <= 128 and s['peak_arb'] <= (256 if strict else 2048)
    assert s['peak_egress'] <= 8 and s['peak_ingress'] <= 16
    assert s['link_busy_ps'] == s['pages']*21334 and s['core_busy_ps'] == s['senses']*32000
    assert s['rx_ticks'] == 4096*s['pages']
    print(name, s['wall_ticks']/3e9, 'ms', 1024*3e12/s['wall_ticks'], 'QPS', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--binary', type=Path, default=ROOT/'build-e038/anns_sg3_replay')
    a = parser.parse_args()
    if Path.cwd()!=ROOT or not re.fullmatch('[a-z0-9-]+',a.run_id) or not __debug__:
        raise SystemExit('Use the repository root, a fresh run ID and assertions enabled.')
    source = [ROOT/p for p in ('src/anns_sg3_replay.cpp','src/hbf_detailed_read.cpp',
              'scripts/prepare_eventlab.py','scripts/sg3_read_overlay.py','scripts/detailed_read_overlay.py',
              'CMakeLists.txt')] + [Path(__file__).resolve()]
    m = json.loads((INPUT/'run.json').read_text())
    assert m['status']=='completed' and all(sha(ROOT/p)==v for p,v in m['raw_sha256'].items())
    base = E/'results'/a.run_id
    base.mkdir()
    raw = base/'raw'
    raw.mkdir()
    version = {rel(p):sha(p) for p in source}
    version.update(binary=sha(a.binary), git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    meta = dict(run_id=a.run_id,experiment_id='E038',created_at=now(),started_at=now(),status='running',
                working_directory=str(ROOT),exit_code=1,command=shlex.join([sys.executable,'-B',*sys.argv]),
                config_paths=[rel(E/'configs/protocol.md'),rel(E/'input/contract.json')],
                source_versions=version,dataset=dict(run=rel(INPUT),manifest_sha256=sha(INPUT/'run.json')),
                environment=dict(cpu=platform.machine(),os=platform.platform(),gpu_ids=[],cpu_threads=2,
                                 cpu_lock=LOCK,python=platform.python_version()),
                raw_paths=[],notes='Frozen GPU timing replay, two complete LAION 30M passes in six SG3 conditions.')
    def save():
        (base/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    save()
    try:
        shutil.copy2(a.binary,raw/'anns_sg3_replay')
        assert sha(raw/'anns_sg3_replay')==version['binary']
        for p in source:
            shutil.copy2(p,raw/p.name)
        meta['reservations']=[]
        for strict in [0,1]:
            for tr in [2,3,4]:
                with open(LOCK,'a') as lock, ThreadPoolExecutor(max_workers=2) as pool:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    meta['reservations'].append(dict(tr=tr,strict=strict,acquired=now()))
                    save()
                    jobs = [pool.submit(launch,raw,tr,strict,i) for i in [0,1]]
                    for job in jobs:
                        job.result()
                    meta['reservations'][-1]['finished']=now()
        meta.update(status='completed',exit_code=0)
    except BaseException:
        meta.update(status='failed',notes=traceback.format_exc())
        raise
    finally:
        files=sorted(p for p in raw.rglob('*') if p.is_file())
        meta.update(finished_at=now(),raw_paths=list(map(rel,files)),raw_sha256={rel(p):sha(p) for p in files})
        save()


if __name__=='__main__':
    main()
