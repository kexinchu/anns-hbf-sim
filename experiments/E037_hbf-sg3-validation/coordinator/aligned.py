"""Post-hoc transfer of the published 100 ns ECC setting to both pilot inputs."""
import fcntl
import gzip
import json
import os
import platform
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import traceback

from offers import HERE, frozen, samples
from pilot import E, LOCK, ROOT, check, now, rel, sha, wire
from paired import RUN


def main(name):
    assert re.fullmatch('[a-z0-9-]+',name) and Path.cwd()==ROOT
    assert frozen()==json.loads((HERE/'frozen.json').read_text())
    out = E/'results'/name
    out.mkdir()
    raw = out/'raw'
    raw.mkdir()
    srcs = [HERE/x for x in ('pilot.py','offers.py','paired.py','aligned.py')]
    meta=dict(experiment_id='E037',run_id=name,command=shlex.join([sys.executable,'-B','-S',*sys.argv]),
              created_at=now(),started_at=now(),status='running',exit_code=1,working_directory=str(ROOT),
              source_versions=dict(checks={rel(p):sha(p) for p in srcs}),
              environment=dict(os=platform.platform(),cpu=platform.machine(),threads=1,lock=LOCK,
                               python=platform.python_version(),gpu_ids=[]),
              dataset=dict(original_runs=RUN,frozen_hash=sha(HERE/'frozen.json')),
              config_paths=[rel(HERE/f) for f in ('pilot.json','alignment.md','frozen.json')],
              raw_paths=[],notes='Post hoc ECC/transport contrast, same binary and offer hashes.')
    def log():
        (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    log()
    try:
        with open(LOCK,'a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            for target,run in RUN.items():
                source=E/'results'/run
                original=json.loads((source/'run.json').read_text())
                cmd=original['engine_command'].copy()
                if target=='detailed':
                    cmd[0]=str(E/'results/cube-001/raw/hbf_detailed_read')
                    cmd+=['--sk-stages','1']
                else:
                    cmd+=['--hbf-ecc-decode-latency-ns','100']
                assert sha(Path(cmd[0]))==original['source_versions']['binary']
                meta['source_versions'][target]=dict(binary=sha(Path(cmd[0])),argv=cmd)
                for tag,rows in samples():
                    source_data=gzip.decompress((source/'raw'/f'{tag}.input.gz').read_bytes())
                    assert source_data==wire(rows,target)
                    with tempfile.TemporaryDirectory() as tmp:
                        proc = subprocess.run(cmd,input=source_data,cwd=tmp,timeout=90,
                                              capture_output=True,env=dict(os.environ,OMP_NUM_THREADS='1'))
                    path=raw/f'{target}-{tag}.jsonl.gz'
                    with path.open('xb') as fp:
                        fp.write(gzip.compress(proc.stdout,compresslevel=2,mtime=0))
                    meta['raw_paths'].append(rel(path))
                    if proc.returncode:
                        raise RuntimeError(f'{target} {tag} {proc.returncode} {proc.stderr[-500:]}')
                    check(proc.stdout,target,rows)
                    print(target,tag,flush=True)
        meta.update(status='completed', exit_code=0)
    except BaseException:
        meta.update(status='failed',notes=traceback.format_exc())
        raise
    finally:
        meta.update(finished_at=now(),raw_sha256={p:sha(ROOT/p) for p in meta['raw_paths']})
        log()


if __name__=='__main__':
    main(sys.argv[1])
