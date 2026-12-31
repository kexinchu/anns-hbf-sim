"""Run each case in both original passes. No synthetic arrival trace."""
import subprocess,sys,shutil
from concurrent.futures import ThreadPoolExecutor
from record import now
from common import *
def replay(out,mode,name):
    case=out/name;case.mkdir()
    root=BIG/out.parent.name/name
    root.mkdir(parents=True)
    controls={'fp32':'base-002','fit320':'small-001'}
    if name in controls:
        ref=P/'results'/controls[name]
        slots=lead=2
        shutil.copyfile(pinned(ref,name+'/fees.csv'),case/'fees.csv')
        config=dict(name=name,slots=2,lead=2,calibrated=True,extra_us=0,reference=rel(ref))
    else:
        from pricing import setup
        config=setup(case,name)
        slots=config['slots'];lead=config['lead']
    put(case/'config.json',dict(**config,backend=mode))
    signed=json.loads(pinned(E/'results/gpu-001','checks.json').read_text())['sq']
    exe=pinned(E/'results/build-002','replay')
    def execute(r):
        cmd=source(r) if name=='fp32' else BIG/'gpu-001'/f'k{slots}'/f'commands{r}.bin'
        if name!='fp32':assert signed[str(cmd)]==sha(cmd)
        summary=case/f'r{r}';summary.mkdir()
        result=root/f'r{r}'
        args=list(map(str,[exe,mode,slots,lead,r,cmd,case/'fees.csv',result,config.get('gate',0)]))
        start=now()
        run=subprocess.run(args,capture_output=True,text=True)
        rec=dict(command=args,started=start,finished=now(),returncode=run.returncode,stdout=run.stdout,stderr=run.stderr,
                 inputs={str(f):sha(f) for f in [exe,case/'fees.csv',cmd]},outputs={str(f):sha(f) for f in result.glob('*')})
        put(summary/'receipt.json',rec)
        assert not run.returncode,rec
        for f in ('groups.csv','stats.json'):shutil.copyfile(result/f,summary/f)
        stats=json.loads((result/'stats.json').read_text())
        print(name,r,1024*3e12/stats['wall_ticks'],stats['peak_slots'],flush=True)
        if name in controls:
            x=json.loads(pinned(ref,f'{name}/r{r}/receipt.json').read_text())
            for f in ('ack.u32','bells.csv'):
                assert sha(result/f)==next(v for p,v in x['outputs'].items() if p.endswith('/'+f)),f
            groups=rows(pinned(ref,f'{name}/r{r}/groups.csv'))
            for a,b in zip(rows(result/'groups.csv'),groups,strict=True):
                assert all(a[x]==b[x] for x in b),(a,b)
            old=json.loads(pinned(ref,f'{name}/r{r}/stats.json').read_text())
            assert all(stats[k]==old[k] for k in stats),{k:(stats[k],old[k]) for k in stats if stats[k]!=old[k]}
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(execute,[0,1]))
if __name__=='__main__':
    assert sys.argv[2] in ('calendar','detailed')
    for case in sys.argv[3:]:replay(Path(sys.argv[1]),sys.argv[2],case)
