"""Run the preregistered, deterministic detailed reads and archive all callbacks."""
import csv
from datetime import datetime, timezone
import fcntl
import gzip
from itertools import product
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import traceback

from sample import HERE, digest
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'tests'))
from detailed_read_contract import replay, analyze, events, command

CONFIG = HERE/'configs'
LOCK = '/tmp/anns-hbf-e031-cpu.lock'
BURST = dict(mode='burst', burst_cap=1)


def scenarios():
    design = json.loads((CONFIG/'design.json').read_text())
    names = ['banks','tr_ps','core_bytes_ns','cores','mocs']
    for serial, choice in enumerate(product(*(design[k] for k in names))):
        opts = dict(zip(names,choice), **BURST, **{k:design[k] for k in ('channels','dies','qd')})
        for local in ('cold','hot'):
            trace = [(i if local=='cold' else i%2,3,2) for i in range(design['ranges'])]
            yield f'{local}-{serial:02}', trace, opts
    manifest = json.loads((CONFIG/'inputs.json').read_text())
    for name, sample in manifest['windows'].items():
        path = CONFIG/(name+'.tsv')
        assert digest(path)==sample['sha256']
        ranges = [tuple(map(int,line.split())) for line in path.read_text().splitlines()]
        assert sum(n*64 for _,_,n in ranges)==sample['useful_bytes']
        for mode, mocs, qd in product(('split','burst'),(1,256),(8,64)):
            yield f'{name}-{mode}-{mocs}-{qd}', ranges, dict(mode=mode,burst_cap=1,mocs=mocs,qd=qd)
    base = dict(channels=1,dies=2,banks=1,tr_ps=123457,core_bytes_ns=7)
    for name, pages, qd, cores in (('serial',[0,2],2,1),('shared',[0,1],2,1),
                                  ('isolated',[0,1],2,2),('fifo',[0,2,0,4,2,0],1,1)):
        yield name, [(p,0,2) for p in pages], dict(**base,qd=qd,cores=cores,**BURST)
    yield 'same-page', [(0,0,64)]*5, dict(**base,qd=5,egress_entries=1,egress_bytes=4096,**BURST)
    yield 'fixed-offset', [(i,0,1) for i in range(300)], dict(channels=1,qd=300,mocs=512,mocs_supported=512)
    for qd in (2,10):
        yield f'pressure-{qd}', [(i,0,64) for i in range(10)], dict(channels=2,qd=qd)
    for mode in ('split','burst'):
        for r in (1,2):
            yield f'boundary-{mode}-{r}', [(0,0,64),(0,63,1),(2,1,63),(1,62,2),(3,5,10)], dict(mode=mode,burst_cap=1,qd=1,mocs=1)


def negative():
    for name, r, options in [
        ('cap', (0,0,64), dict(mode='burst')), ('egress',(0,0,64),dict(egress_bytes=4095,**BURST)),
        ('cross',(0,63,2),BURST), ('zero',(0,0,0),{}), ('tr',(0,0,1),dict(tr_ps=0)),
        ('core',(0,0,1),dict(core_bytes_ns=0)), ('reserved',(0,0,1),dict(mocs=2)),
        ('excess',(0,0,1),dict(mocs=512)), ('qd',(0,0,1),dict(qd=0)), ('topology',(0,0,1),dict(dies=2,cores=3))
    ]:
        yield name,[r],options


def archive(raw, exe):
    def record(name, ranges, kw, bad):
        cmd=command(exe, kw)
        proc=replay(exe,ranges,**kw)
        with gzip.open(raw/(name+'.jsonl.gz'),'xt',compresslevel=3) as f:
            f.write(proc.stdout)
        with (raw/'cases.jsonl').open('a') as f:
            json.dump(dict(name=name, expected_failure=bad, argv=cmd[1:], ranges=ranges,
                           returncode=proc.returncode, stderr=proc.stderr),f)
            f.write('\n')
        if bad:
            assert proc.returncode==1 and proc.stderr.startswith('hbf_detailed_read:') and not proc.stdout
        elif proc.returncode:
            raise RuntimeError((name,proc.returncode,proc.stderr))
    for name,ranges,kw in scenarios():
        record(name,ranges,kw,False)
    for name,ranges,kw in negative():
        record('reject-'+name,ranges,kw,True)


def summarize(raw, out):
    rows = []
    for line in (raw/'cases.jsonl').read_text().splitlines():
        case = json.loads(line)
        name = case['name']
        with gzip.open(raw/(name+'.jsonl.gz'),'rt') as f:
            text=f.read()
        if case['expected_failure']:
            assert case['returncode']==1 and case['stderr'] and not text
            continue
        assert not case['returncode'] and not case['stderr']
        stream = events(text)
        c = stream[0]
        facts = analyze(stream,[tuple(r) for r in case['ranges']])
        rows.append(dict(name=name,**{k:c[k] for k in ('mode','channels','dies','banks','cores','core_bytes_ns','tr_ps','mocs','qd')},
                         **{k:v for k,v in facts.items() if k!='kind'}))
    assert len(rows) == 92
    table = {row['name']:row for row in rows}
    assert table['isolated']['elapsed_ps'] < table['shared']['elapsed_ps'] < table['serial']['elapsed_ps']
    assert table['fifo']['senses']==4 and table['same-page']['senses']==1
    assert table['pressure-10']['peak_device']==256 and table['pressure-2']['peak_host']==64
    assert table['fixed-offset']['peak_device']==300
    for mode in ('split','burst'):
        def read(n):
            return gzip.decompress((raw/f'boundary-{mode}-{n}.jsonl.gz').read_bytes())
        assert read(1)==read(2)
    for row in rows:
        if row['name'].startswith('cold-'):
            assert row['senses']==64
        if row['name'].startswith('hot-'):
            assert row['senses']==2
    with out.open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('PASS 92 valid executions, 10 expected rejections, 2 deterministic repeat pairs')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def main(run_id, exe):
    if not run_id or not all(x.isalnum() or x in '-_' for x in run_id):
        raise ValueError('invalid run ID')
    raw=HERE/'results'/run_id/'raw'
    raw.mkdir(parents=True)
    metadata=raw.parent/'run.json'
    script=Path(__file__).resolve()
    files=[ROOT/'CMakeLists.txt', ROOT/'scripts/prepare_eventlab.py', ROOT/'src/hbf_detailed_read.cpp',
           ROOT/'tests/detailed_read_contract.py',*sorted((ROOT/'scripts').glob('*overlay.py')),*sorted((HERE/'code').glob('*.py'))]
    configs=[CONFIG/n for n in ['inputs.json','design.json','prefix.tsv','holdout.tsv']]
    def rel(p):
        return str(p.relative_to(ROOT))
    def head(d):
        return subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()
    source=dict(git=head(ROOT),eventlab=head(ROOT/'vendor/EventLab'),binary=digest(exe),
                sha256={rel(x):digest(x) for x in files+configs})
    meta=dict(run_id=run_id,experiment_id='E036',created_at=stamp(),status='running',started_at=stamp(),
              command=shlex.join([sys.executable,rel(script),run_id,rel(exe)]),working_directory=str(ROOT),
              source_versions=source,environment=dict(python=platform.python_version(),platform=platform.platform(),
                  cpu_lock=LOCK,cpu_threads=1,gpu=0,build='Release'),
              dataset=json.loads((CONFIG/'inputs.json').read_text()),config_paths=list(map(rel,configs)),
              raw_paths=[],notes='One process per scenario, no wall-time benchmark.',exit_code=None)
    metadata.write_text(json.dumps(meta,indent=2)+'\n')
    try:
        shutil.copy2(exe,raw/'hbf_detailed_read')
        (raw/'source.json').write_text(json.dumps(source,indent=2)+'\n')
        with open(LOCK,'a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            archive(raw,raw/'hbf_detailed_read')
            summarize(raw,HERE/'analysis'/(run_id+'.csv'))
        meta.update(status='completed',exit_code=0)
    except BaseException:
        (raw/'failure.txt').write_text(traceback.format_exc())
        meta.update(status='failed',exit_code=1,notes='See raw/failure.txt. Preserved without retrying in this directory.')
        raise
    finally:
        meta.update(finished_at=stamp(),raw_paths=[rel(p) for p in sorted(raw.iterdir())])
        metadata.write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='analyze':
        summarize(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        main(sys.argv[1],Path(sys.argv[2]).resolve())
