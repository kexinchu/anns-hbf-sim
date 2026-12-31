"""Rebuild deterministic inputs and collect genuine HostDriver/DeviceDriver runs."""
import csv, fcntl, gzip, hashlib, json, os, platform, shlex, shutil, subprocess, sys, time, traceback
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
PUBLIC=HERE/'coordinator/public'
LOCK='/tmp/anns-hbf-e031-cpu.lock'
MIB=2**20


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(p):
    return sha(p.read_bytes())


def rel(p):
    return str(p.relative_to(ROOT))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def public(key):
    path=PUBLIC/(key+'.csv')
    assert digest(path)==json.loads((PUBLIC/'manifest.json').read_text())[path.name]['sha256']
    return list(csv.DictReader(path.read_text().splitlines()))


def profile(ch=1, dies=4, banks=32, planes=8, **options):
    assert 32768%(dies*banks)==0
    return dict(dict(channels=ch,dies=dies,banks=banks,planes=planes,blocks=32768//(dies*banks),
                     require_32g=1,cores=2,core_bytes_ns=128,tr_ps=2000000,sk_stages=1,
                     link_rate=192,port_ids=128,mocs=4096,mocs_supported=4096,
                     qd=128*ch,burst_cap=1,mode='burst',summary_only=1),**options)


def page(i,c):
    """Map stream page to EventLab global page. A lossless permutation per 128-page stripe."""
    ch=c['channels']
    local,h=i//ch,i%ch
    if c['planes']>1:
        assert (c['dies'],c['banks'],c['planes'])==(4,32,8)
        bank=local%16
        die=bank%4
        lane=bank//4 + 4*((local//16)%8)
        local=local//128*128+die*32+lane
    return local*ch+h


def trace(c,n,beats,path):
    if path=='same-bank':
        assert n==8 and c['channels']==1
        return ''.join(f'{page(i*16,c)} 0 {beats}\n' for i in range(n)).encode()
    if path=='one-aligned':
        assert (c['dies'],c['banks'],c['planes'])==(4,4,1)
        def remap(i):
            x,h=divmod(i,c['channels'])
            return (x//16*16+(x%4)*4+(x%16)//4)*c['channels']+h
        return ''.join(f'{remap(i)} 0 {beats}\n' for i in range(n)).encode()
    if path=='warm':
        span=c['channels']*c['dies']*c['banks']
        assert c['warm']
    else:
        span=n
    return ''.join(f'{page(i%span,c)} 0 {beats}\n' for i in range(n)).encode()


def cases(suite):
    if suite=='coldpack':
        for name,c,n,beats,path in cases('small'):
            if name.startswith(('split-','burst-')):
                yield name,dict(c,warm=0),n,beats,'cold'
    elif suite=='threshold':
        for ch,rate,minimum in [(16,192,4225),(1,188,37676)]:
            for pages in (minimum-1,minimum):
                yield f'critical-{rate}-{pages}',profile(ch=ch,link_rate=rate),pages*ch,64,'cold'
    elif suite=='contrast':
        for serial in (0,1):
            yield f'bank8-{serial}',profile(serial_bank=serial,summary_only=0),8,64,'same-bank'
        for size in (1,2):
            yield f'aligned-192-{size}',profile(ch=16,banks=4,planes=1),size*4096,64,'one-aligned'
    elif suite=='small':
        for name,kw in [('plane',{}),('strict',dict(serial_bank=1)),('port16',dict(port_ids=16)),
                        ('tsv32',dict(core_bytes_ns=32)),('one',dict(banks=4,planes=1)),
                        ('section46',dict(banks=16,planes=1)),('table3',dict(dies=1,banks=16,planes=1,cores=1)),
                        ('e036',dict(banks=16,planes=1,cores=1,core_bytes_ns=16,tr_ps=20000000,sk_stages=0,link_rate=188))]:
            yield name,profile(ch=16,**kw),4096,64,'cold'
        for n in [1,3,64]:
            for b in [1,16,32,64]:
                for mode in ['split','burst']:
                    yield f'{mode}-{n}-{b}',profile(mode=mode,port_ids=4096,sk_stages=0,
                        link_rate=188,summary_only=0,qd=4,warm=1),n,b,'warm'
        for name,kw in [('one-cold',{}),('one-warm',dict(warm=1)),('strict-pair',dict(serial_bank=1)),('planes-pair',{})]:
            yield name,profile(summary_only=0,**kw),1 if 'one' in name else 17,64,'warm' if kw.get('warm') else 'cold'
    elif suite=='service':
        for r in public('external_summary'):
            ch=int(r['channels'])
            c=profile(ch=ch,dies=1,banks=1,planes=1,cores=1,core_bytes_ns=192,
                      tr_ps=int(r['tr_us'])*10**6,pace_ps=10000 if r['arrival']=='burst' else 50000000,
                      sk_stages=0,qd=64,summary_only=0)
            yield r['name'],c,64,64,'cold'
    elif suite=='media':
        for r in public('media_saturation'):
            ch=int(r['channels'])
            c=profile(ch=ch,dies=1,banks=int(r['subarrays'])//ch,planes=1,cores=1,core_bytes_ns=192,
                      tr_ps=15000000,sk_stages=0,qd=int(r['producers']),port_ids=4096,
                      producer_stride=1,summary_only=0)
            yield r['name'],c,int(r['pages']),1,'cold'
    elif suite in ('cube','module','long','sk','split','cold16','hot16','cold32','hot32'):
        arms=[('cold',{}),('warm',dict(warm=1))]
        sizes=[1,2]
        channels=16
        budgets=[188,192]
        if suite=='long': sizes=[128,256]; channels=1
        if suite=='module': sizes=[1,2,16,32]; channels=1
        if suite=='sk':
            budgets=[192]
            arms=[('cold',{}),('strict',dict(serial_bank=1)),('one',dict(banks=4,planes=1)),
                  ('port16',dict(port_ids=16)),('tsv32',dict(core_bytes_ns=32))]
        if suite=='split':
            arms=[('split',dict(mode='split',warm=1,sk_stages=0,qd=4,port_ids=4096))]
            channels=1
        if suite in ('cold16','hot16','cold32','hot32'):
            sizes=[int(suite[-2:])]
            arms=[arms[int(suite.startswith('hot'))]]
        for rate in budgets:
            for name,kw in arms:
                for mb in sizes:
                    c=profile(ch=channels,link_rate=rate,**kw)
                    yield f'{name}-{rate}-{mb}',c,mb*256*channels,64,'warm' if kw.get('warm') else 'cold'
    else:
        raise ValueError(suite)


def width(suite):
    return 2 if suite in ('hot32','long') else 1


def execute(raw,exe,suite,args):
    name,c,n,beats,path=args
    data=trace(c,n,beats,path)
    cmd=[str(exe)]+[str(x) for k,v in c.items() for x in ('--'+k.replace('_','-'),v)]
    with gzip.open(raw/(name+'.tsv.gz'),'xb',compresslevel=2) as f:
        f.write(data)
    item=dict(name=name,argv=cmd[1:],input_sha256=sha(data),n=n,beats=beats,path=path)
    print(suite,name,stamp(),flush=True)
    before=time.monotonic()
    try:
        proc=subprocess.run(cmd,input=data,capture_output=True,timeout=240)
        item.update(returncode=proc.returncode,stderr=proc.stderr.decode())
        output=proc.stdout
    except subprocess.TimeoutExpired as err:
        item.update(returncode=124,stderr='240 s timeout')
        output=err.stdout or b''
    item['host_elapsed']=time.monotonic()-before
    with gzip.open(raw/(name+'.jsonl.gz'),'xb',compresslevel=2) as f:
        f.write(output)
    item['output_sha256']=sha(output)
    return item,output


def collect(raw,exe,suite):
    points=list(cases(suite))
    jobs=width(suite)
    # One common exclusive reservation. Each child simulator is single-threaded.
    for i in range(0,len(points),jobs):
        group=points[i:i+jobs]
        with open(LOCK,'a') as lock,ThreadPoolExecutor(max_workers=jobs) as pool:
            fcntl.flock(lock,fcntl.LOCK_EX)
            runs=list(pool.map(lambda args: execute(raw,exe,suite,args),group))
        with (raw/'cases.jsonl').open('a') as f:
            for item,_ in runs:
                f.write(json.dumps(item)+'\n')
        for (name,c,n,beats,path),(item,output) in zip(group,runs,strict=True):
            if item['returncode']:
                raise RuntimeError(str(item))
            lines=output.splitlines()
            cfg,r=map(json.loads,[lines[0],lines[-1]])
            assert r['drained']==1 and r['requests']==n and r['senses']==(0 if path=='warm' else n)
            assert r['commands']==(n if c['mode']=='burst' else n*beats)
            assert r['useful_bytes']==n*beats*64==r['beats']*64
            assert cfg['capacity_bytes']==c['channels']*(32<<30)
            assert r['elapsed_ps']==r['last_response_ps'] and r['elapsed_ps']>=r['max_link_ps']
            print(name,r['elapsed_ps'],round(r['useful_bytes']/r['elapsed_ps'],5),'TB/s',round(item['host_elapsed'],2),'s',flush=True)


def main(run,suite,exe):
    assert run.replace('-','').isalnum()
    raw=HERE/'results'/run/'raw'
    raw.mkdir(parents=True)
    md=raw.parent/'run.json'
    files=[ROOT/'CMakeLists.txt',ROOT/'scripts/prepare_eventlab.py',ROOT/'src/hbf_detailed_read.cpp',
           *sorted((ROOT/'scripts').glob('*overlay.py')),Path(__file__).resolve()]
    inputs=[HERE/'configs/protocol.md',*sorted(PUBLIC.glob('*.csv')),PUBLIC/'manifest.json']
    if suite in ('threshold','coldpack'):
        inputs.append(HERE/f'configs/{suite}.md')
    if width(suite)>1:
        inputs.append(HERE/'configs/resources.md')
    def git(p):
        return subprocess.check_output(['git','-C',p,'rev-parse','HEAD'],text=True).strip()
    source=dict(git=git(ROOT),eventlab=git(ROOT/'vendor/EventLab'),binary=digest(exe),
                sha256={rel(p):digest(p) for p in inputs+files})
    meta=dict(run_id=run,experiment_id='E037',created_at=stamp(),started_at=stamp(),status='running',
              working_directory=str(ROOT),command=shlex.join([sys.executable,*sys.argv]),
              source_versions=source,environment=dict(cpu_threads=width(suite),cpu_lock=LOCK,gpu=0,
                    platform=platform.platform(),python=platform.python_version(),build='Release'),
              dataset=dict(suite=suite,description='Deterministic synthetic transactions. Public calibration only.'),
              raw_paths=[],config_paths=list(map(rel,inputs)),exit_code=None,notes='Single execution per deterministic case.')
    md.write_text(json.dumps(meta,indent=2)+'\n')
    try:
        for f in files+inputs:
            target=raw/'source'/rel(f)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,target)
        shutil.copy2(exe,raw/'hbf_detailed_read')
        collect(raw,raw/'hbf_detailed_read',suite)
        meta.update(status='completed',exit_code=0)
    except BaseException:
        (raw/'failure.txt').write_text(traceback.format_exc())
        meta.update(status='failed',exit_code=1,notes='See raw/failure.txt for preserved failure.')
        raise
    finally:
        meta.update(finished_at=stamp(),raw_paths=[rel(f) for f in sorted(raw.rglob('*')) if f.is_file()])
        md.write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],Path(sys.argv[3]).resolve())
