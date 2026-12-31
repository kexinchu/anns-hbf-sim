"""Independent all-IDs test. A timeout can validate no completed throughput."""
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
import time

from exercise import HERE, ROOT, sha, write_json
from independent import audit, check


def run():
    directory = HERE / sys.argv[1]
    check(directory.parent == HERE and directory.name.isidentifier(), 'new simple run name required')
    directory.mkdir()
    exe = ROOT/'build/e036/hbf_detailed_read'
    trace = [(i, 0, 64) for i in range(257)]
    cfg = dict(channels=1, dies=1, banks=1, cores=1, core_bytes_ns=16, tr_ps=20000000, qd=257,
               mode='split',burst_cap=0, mocs=16384, mocs_supported=16384,
               egress_entries=8,egress_bytes=32768)
    cmd = [str(exe)]
    for k,v in cfg.items():
        cmd.extend(['--' + k.replace('_','-'),str(v)])
    write_json(directory/'environment.json', dict(argv=cmd, utc=datetime.now(timezone.utc).isoformat(),
               cpus=sorted(os.sched_getaffinity(0)), gpu=os.getenv('CUDA_VISIBLE_DEVICES'), limit_seconds=120,
               sha256=sha(exe), runner_sha=sha(HERE/'full_window.py'),oracle_sha=sha(HERE/'independent.py')))
    source = directory/'input.tsv'
    stream = directory/'events.jsonl'
    source.write_text(''.join(f'{p}\t{f}\t{k}\n' for p,f,k in trace))
    started = time.monotonic()
    with source.open('rb') as src, stream.open('xb') as out, (directory/'stderr.log').open('xb') as err:
        try:
            code = subprocess.run(cmd, cwd=directory, stdin=src,stdout=out,stderr=err,timeout=120).returncode
        except subprocess.TimeoutExpired:
            code = 124
    write_json(directory/'exit.json',dict(exit=code,elapsed_seconds=time.monotonic()-started,
               input_sha=sha(source), raw_sha=sha(stream), err_sha=sha(directory/'stderr.log')))
    if code:
        sys.exit(code)
    with stream.open() as raw:
        metrics = audit([json.loads(s) for s in raw], trace, cfg)
    check(metrics['peak_host']==metrics['peak_accepted']==16384 and metrics['commands']==16448,
          'window did not fill')
    write_json(directory/'results.json',metrics)
    print(metrics)


if __name__ == '__main__':
    run()
