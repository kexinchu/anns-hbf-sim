"""Replay both immutable GPU command streams on an exact SG3 calendar or full EventLab."""
from concurrent.futures import ThreadPoolExecutor
import subprocess,shutil,sys,re
from common import *
from record import now

def config(name):
    parts=name.split('x')
    tax=0 if name=='base' else int(parts[1]) if len(parts)>1 else 2
    p=parts[0]
    desc=dict(name=name,fee_ticks=tax*TICKS,fee_us=tax,watermark=0,slots=4,lead=3,gate=0)
    if p.startswith('match'):
        target=p[5:];src=[]
        for s in sorted((E/'results').glob(f'*/raw/{target}/config.json')):
            run=s.parents[2]
            if json.loads((run/'run.json').read_text())['status']!='completed':continue
            c=json.loads(pinned(run,f'{target}/config.json').read_text())
            if c['backend']=='calendar':src.append(run)
        assert len(src)==1,(p,src)
        periods=[]
        for r in (0,1):
            u=json.loads(pinned(src[0],f'{target}/r{r}/budget.json').read_text())
            periods.append(round(u['reservation_ticks']/N))
        return dict(**desc,mode='static',periods=periods,source_id=src[0].name,source_case=target)
    m=re.fullmatch(r'(phase|ahead|cross|guard|static|base)(\d+)?(?:w(\d+))?',p)
    assert m,p
    mode=m[1];period=3*int(m[2] or '1000');desc['watermark']=int(m[3] or '0')
    return dict(**desc,mode=mode,periods=[period]*2)

def replay(out,backend,name):
    case=out/name;case.mkdir()
    root=BIG/out.parent.name/name;root.mkdir(parents=True)
    cfg=config(name);cfg.update(backend=backend)
    fees=pinned(old,'k4l3/fees.csv');shutil.copyfile(fees,case/'fees.csv')
    exe=pinned(E/'results/build-002','replay')
    cfg.update(original_fees=str(fees),price_sha=sha(fees),commands='E054/gpu-001/k4',
               score_keys=sha(pinned(A/'results/score-002','keys.npz')))
    put(case/'config.json',cfg)
    def execute(r):
        cmd=source(r)
        summary=case/f'r{r}';summary.mkdir()
        result=root/f'r{r}'
        args=list(map(str,[exe,backend,4,3,r,cmd,case/'fees.csv',result,cfg['mode'],cfg['periods'][r],
                           cfg['watermark'],cfg['fee_ticks']]))
        started=now()
        run=subprocess.run(args,capture_output=True,text=True)
        rec=dict(command=args,started=started,finished=now(),returncode=run.returncode,stdout=run.stdout,stderr=run.stderr,
                 inputs={str(f):sha(f) for f in [exe,case/'fees.csv',cmd]},outputs={str(f):sha(f) for f in result.glob('*')})
        put(summary/'receipt.json',rec)
        assert not run.returncode,rec
        for file in ('stats.json','phase.csv','groups.csv'):shutil.copyfile(result/file,summary/file)
        raw=json.loads((result/'stats.json').read_text())
        if name=='base':
            parent=json.loads(pinned(old,f'k4l3/r{r}/receipt.json').read_text())
            for p,h in parent['outputs'].items():assert sha(result/Path(p).name)==h,p
        decisions=rows(result/'decisions.csv')
        assert len(decisions)==raw['bells']
        reservation=sum(int(x['period'])*int(x['count']) for x in decisions)
        pages=sum(int(x['count']) for x in decisions if int(x['period'])>3000)
        put(summary/'budget.json',dict(reservation_ticks=reservation,slow_pages=pages,nominal_ns=reservation/3000/N))
        phase=rows(summary/'phase.csv')
        assert sum(int(x['rx']) for x in phase)==4096*N
        free=sum(int(x['free_ticks']) for x in rows(fees) if int(x['rep'])==r)
        def duration(tag):return sum(int(x['end'])-int(x['begin']) for x in phase if x['phase']==tag)
        print(name,r,'qps',round(1024*3e12/raw['wall_ticks'],3),'loss',round((duration('score')-free)/16/TICKS,3),
              'wait',round(duration('wait')/16/TICKS,3),'slow%',round(pages/N*100,2),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(execute,[0,1]))
if __name__=='__main__':
    assert sys.argv[2] in ('calendar','detailed')
    for case in sys.argv[3:]:replay(Path(sys.argv[1]),sys.argv[2],case)
