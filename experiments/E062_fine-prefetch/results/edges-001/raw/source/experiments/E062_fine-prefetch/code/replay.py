"""Paired E054 replay with a configurable feedback limit. SHA-256 traces stay bounded in size."""
import re,sys,subprocess,shutil
from concurrent.futures import ThreadPoolExecutor
from common import *
from record import now
def parse(name):
    if name=='base':return dict(name=name,slots=4,mode='fixed',lead=3,low=3,high=3,fee_ns=0,price='orig')
    m=re.fullmatch(r'(nom|flat|cal|zero)-(l|p|w|a|b)(\d+)(?:-(\d+))?(?:s(\d+))?',name)
    assert m,name
    price,mode,lo,hi,ns=m.groups()
    mode={'l':'fixed','p':'phase','w':'water','a':'load50','b':'load80'}[mode]
    lead=int(lo) if mode=='fixed' else 16
    lo=int(lo);hi=int(hi or lo)
    ns=int(ns or ('0' if mode=='fixed' else '50'))
    assert lo<=hi<=lead and hi<=64
    return dict(name=name,slots=64,mode=mode,lead=lead,low=lo,high=hi,fee_ns=ns,price=price)
def prices(case,cfg):
    price=cfg['price'];dest=case/'fees.csv'
    if price=='orig':src=pinned(old,'k4l3/fees.csv')
    else:
        lib=E/'results/cal-price-001'
        src=pinned(lib,{'nom':'nom','zero':'zero','cal':'fees','flat':'nom'}[price]+'.csv')
    if price!='flat':shutil.copyfile(src,dest)
    else:
        data=rows(src)
        for r in (0,1):
            for b in range(16):
                part=[a for a in data if (int(a['rep']),int(a['batch']))==(r,b)]
                n=len(part);fee=2*TICKS*(n-3)
                for j,p in enumerate(part):
                    p['pre_ticks']=int(p['pre_ticks'])+round(fee*(j+1)/n)-round(fee*j/n)
        save(dest,data)
    cfg.update(price_source=rel(src),price_sha=sha(src),fees_sha=sha(dest))
def replay(out,backend,name):
    case=out/name;case.mkdir()
    cfg=parse(name);cfg.update(backend=backend)
    prices(case,cfg)
    cfg['build']='build-002' if cfg['mode'].startswith('load') else 'build-001'
    exe=pinned(E/'results'/cfg['build'],'replay')
    gpu=pinned(E/'results/cal-gpu-001','checks.json')
    signed=json.loads(gpu.read_text())['sq']
    cfg.update(calibration_sha=sha(gpu),original_answer_sha=sha(pinned(A/'results/score-002','keys.npz')))
    put(case/'config.json',cfg)
    def execute(r):
        cmd=source(r);root=case/f'r{r}'
        files=ROOT/'build/e062-cal/cal-gpu-001'/f"k{cfg['slots']}"/f'commands{r}.bin'
        actual=signed[str(files)]
        args=list(map(str,[exe,backend,cfg['slots'],cfg['lead'],r,cmd,case/'fees.csv',root,
                          cfg['mode'],cfg['low'],cfg['high'],3000*cfg['fee_ns']]))
        start=now();run=subprocess.run(args,capture_output=True,text=True)
        rec=dict(command=args,started=start,finished=now(),returncode=run.returncode,stdout=run.stdout,stderr=run.stderr,
                 inputs={str(f):sha(f) for f in (exe,case/'fees.csv',cmd,gpu)},expected_sq=actual,
                 outputs={str(f):sha(f) for f in root.glob('*')})
        put(case/f'receipt{r}.json',rec);assert not run.returncode,rec
        proof=rows(root/'proof.csv')[0]
        assert proof['sq']==actual,(actual,proof)
        if name=='base':
            oldrec=json.loads(pinned(old,f'k4l3/r{r}/receipt.json').read_text())
            for p,h in oldrec['outputs'].items():
                if p.endswith('ack.u32'):assert proof['ack']==h
                else:assert sha(root/Path(p).name)==h,p
        raw=json.loads((root/'stats.json').read_text())
        f=[x for x in rows(case/'fees.csv') if int(x['rep'])==r]
        groups=rows(root/'groups.csv')
        assert sum(int(x['pages']) for x in f)==N and len(groups)==len(f)
        free=sum(int(x['free_ticks']) for x in f)
        runtime=sum(int(x['done'])-int(x['core']) for x in groups)
        wait=sum(int(x['wait']) for x in groups)
        print(name,r,'qps',round(1024*3e12/raw['wall_ticks'],3),'loss',round((runtime-free)/16/TICKS,3),
              'wait',round(wait/16/TICKS,3),'peak',raw['peak_slots'],flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(execute,(0,1)))
if __name__=='__main__':
    assert sys.argv[2] in ('calendar','detailed')
    for name in sys.argv[3:]:replay(Path(sys.argv[1]),sys.argv[2],name)
