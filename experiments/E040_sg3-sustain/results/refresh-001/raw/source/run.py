"""Record immutable E040 runs under the two-worker project CPU reservation."""
import argparse, concurrent.futures, csv, datetime, fcntl, hashlib, json, os, platform
from pathlib import Path
import re, shlex, shutil, subprocess, sys

E=Path(__file__).resolve().parents[1]
ROOT=E.parents[1]
H=E.parent/'E039_gpu-ftl-sg3'
REF=H/'results/stable-001'
INP=REF/'raw/input'
N=11559448
CASES={'base':(8,1000,4096,1000),'half':(4,1000,4096,1000),'pair':(2,1000,4096,1000),
       'bank':(1,1000,4096,1000),'port15':(8,1500,4096,1000),'port20':(8,2000,4096,1000),
       'sink25':(8,1000,4916,1000),'loss110':(8,1000,4096,1100)}

POLICIES=('batch8','slice8','slice1','auto8','meta')
CASES.update({k:CASES['base'] for k in POLICIES})

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def load(f):return json.loads(f.read_text())
def rel(f):return str(f.relative_to(ROOT))
def digest(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def save(f,d):
    with f.open('x') as h:json.dump(d,h,indent=2,ensure_ascii=False)

def run_case(raw,spec,rep):
    parallel,ps,sink,loss=CASES[spec]
    dest=raw/f'{spec}-r{rep}';dest.mkdir()
    cmd=list(map(str,[raw/'anns_sg3_replay','--limits',parallel,ps,sink,loss,'--gpu-sq',INP,rep,2,
                     int(parallel==1),dest]))
    if spec in POLICIES:
        cmd[1:1]=['--maintenance',spec,str(raw/f'plan{rep}.txt')]
    start=now()
    pr=subprocess.run(cmd,capture_output=True,text=True,cwd=ROOT,timeout=700)
    save(dest/'receipt.json',dict(command=cmd,started_at=start,finished_at=now(),returncode=pr.returncode,
                                 stdout=pr.stdout,stderr=pr.stderr))
    if pr.returncode:raise RuntimeError(pr.stderr)
    x=load(dest/'stats.json')
    assert x['drained'] and x['pages']==x['delivered']==x['cq_retired']==N
    assert x['peak_port']<=128 and x['peak_qd']<=20000 and x['peak_arb']<=256*parallel
    assert x['rx_ticks']==sink*N and (dest/'ack.u32').stat().st_size==4*N
    assert x['parallel']==parallel and x['issue_ps']==ps and x['sink_ticks']==sink and x['loss_permille']==loss
    if spec in POLICIES:
        assert x['maintenance']==spec and x['moves']==(0 if spec=='meta' else 10)
        assert x['drain_ticks']>=x['wall_ticks'] and (dest/'physical.u32').stat().st_size==4*N
        assert x['core_busy_ps']==(x['senses']+2*x['maintenance_pages'])*32000
    if spec=='base':
        old=REF/f'raw/plane-2-r{rep}'
        assert load(old/'stats.json').items()<=x.items()
        for f in ['groups.csv','bells.csv','ack.u32']:assert digest(dest/f)==digest(old/f)
    print(dest.name,x['wall_ticks'],round(1024*3e12/x['wall_ticks'],3),flush=True)

def main(args):
    assert __debug__ and re.fullmatch('[a-z0-9-]+',args.id) and len(args.specs)==len(set(args.specs))
    binary=args.binary.resolve()
    target=E/'results'/args.id
    target.mkdir()
    raw=target/'raw';raw.mkdir()
    lock=Path('/tmp/anns-hbf-e031-cpu.lock')
    meta=dict(run_id=args.id,experiment_id='E040',status='pending',created_at=now(),
        command=shlex.join([sys.executable,'-B',*sys.argv]),working_directory=str(ROOT),
        config_paths=[rel(E/'configs/protocol.md')],exit_code=1,raw_paths=[],environment=dict(
            cpu=platform.processor() or platform.machine(),system=platform.platform(),python=platform.python_version(),
            compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],workers=2,lock=str(lock)),
        dataset=dict(name='E039 stable 2 x LAION 30M 1024',manifest=rel(REF/'run.json'),sha256=digest(REF/'run.json')),
        source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    def update():
        f=target/'run.tmp';save(f,meta);f.replace(target/'run.json')
    update()
    with lock.open('a+') as h:
        fcntl.flock(h,fcntl.LOCK_EX)
        meta.update(status='running',started_at=now());update()
        try:
            inputs=load(REF/'run.json')
            hashes={rel(f):digest(f) for f in INP.iterdir()}
            assert inputs['status']=='completed' and hashes.items()<=inputs['raw_sha256'].items()
            save(raw/'inputs.json',dict(specs={key:CASES[key] for key in args.specs},inputs=hashes))
            paths=[ROOT/'src/anns_sg3_replay.cpp',ROOT/'src/gpu_ftl.hpp',*ROOT.glob('src/sg3*.hpp'),
                   Path(__file__).resolve(),E/'configs/protocol.md']
            if any(spec in POLICIES for spec in args.specs):
                from plan import make
                gpu=E/'results/gpu-002'
                meta['dataset'].update(gpu_run=rel(gpu/'run.json'),gpu_manifest=digest(gpu/'run.json'))
                meta['config_paths'].append(rel(E/'configs/maintenance.md'))
                paths.extend([E/'code/plan.py',E/'configs/maintenance.md'])
                for rep in (0,1):make(gpu,rep,raw/f'plan{rep}.txt')
            (raw/'source').mkdir()
            for path in paths:shutil.copyfile(path,raw/'source'/path.name)
            shutil.copy2(binary,raw/'anns_sg3_replay')
            meta['source_versions'].update(sha256={rel(f):digest(f) for f in paths+[binary]})
            update()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                for spec in args.specs:
                    jobs=[pool.submit(run_case,raw,spec,r) for r in (0,1)]
                    for j in jobs:j.result()
            meta.update(status='completed',exit_code=0)
        except BaseException as ex:
            meta.update(status='failed',notes=repr(ex));raise
        finally:
            hashes={rel(f):digest(f) for f in sorted(raw.rglob('*')) if f.is_file()}
            meta.update(finished_at=now(),raw_sha256=hashes,raw_paths=list(hashes))
            update()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id');p.add_argument('specs',nargs='+',choices=CASES)
    p.add_argument('--binary',type=Path,default=ROOT/'build-e040/anns_sg3_replay')
    main(p.parse_args())
