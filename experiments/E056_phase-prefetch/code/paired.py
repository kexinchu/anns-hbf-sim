"""Replay both immutable GPU command streams on an exact SG3 calendar or full EventLab."""
from concurrent.futures import ThreadPoolExecutor
import subprocess,shutil,sys,re
from common import *
from record import now

from replay import config

def calibrated(case,name):
    signal,kind=name.split('x')
    if kind not in ('paired','phase','guard'):return config(name)
    cfg=config(signal)
    tariff=cfg['mode'] if kind=='paired' else kind
    assert tariff in ('phase','guard')
    src=pinned(E/'results/price-001','paired.csv')
    data=[]
    for x in rows(src):
        b,j=divmod(int(x['epoch'])-1,3)
        data.append(dict(rep=int(x['rep']),batch=b,group=j,
                         fee_ticks=max(0,int(x[tariff+'_raw_ns']))*3000))
    assert len(data)==96
    save(case/'extra.csv',data)
    mean=sum(x['fee_ticks'] for x in data)/96
    cfg.update(name=name,paired=True,fee_us=mean/TICKS,fee_ticks=mean,tariff=tariff,
               measurements=str(src),measurements_sha=sha(src))
    return cfg

def replay(out,backend,name):
    case=out/name;case.mkdir()
    root=BIG/out.parent.name/name;root.mkdir(parents=True)
    cfg=calibrated(case,name);cfg.update(backend=backend)
    fees=pinned(old,'k4l3/fees.csv');shutil.copyfile(fees,case/'fees.csv')
    exe=pinned(E/'results/build-003','replay')
    cfg.update(original_fees=str(fees),price_sha=sha(fees),commands='E054/gpu-001/k4',
               score_keys=sha(pinned(A/'results/score-002','keys.npz')))
    put(case/'config.json',cfg)
    def execute(r):
        cmd=source(r)
        summary=case/f'r{r}';summary.mkdir()
        result=root/f'r{r}'
        args=list(map(str,[exe,backend,4,3,r,cmd,case/'fees.csv',result,cfg['mode'],cfg['periods'][r],
                           cfg['watermark'],case/'extra.csv' if cfg.get('paired') else cfg['fee_ticks']]))
        started=now()
        run=subprocess.run(args,capture_output=True,text=True)
        rec=dict(command=args,started=started,finished=now(),returncode=run.returncode,stdout=run.stdout,stderr=run.stderr,
                 inputs={str(f):sha(f) for f in [exe,case/'fees.csv',cmd]},outputs={str(f):sha(f) for f in result.glob('*')})
        if cfg.get('paired'):rec['inputs'][str(case/'extra.csv')]=sha(case/'extra.csv')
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
