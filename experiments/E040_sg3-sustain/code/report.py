"""Verify the compact raw ledgers and recalculate per-pass E040 results."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

CASES = {'limits-001': ('base','half','pair','bank','port15','port20','sink25','loss110'),
         'refresh-001': ('meta','batch8','slice8','slice1','auto8')}
N = 11_559_448
SCALE = 3_000_000_000_000

def digest(b):
    return hashlib.sha256(b).hexdigest()

def pack(target):
    E = Path(__file__).resolve().parent.parent
    ROOT = E.parent.parent
    with ZipFile(target,'x',ZIP_DEFLATED) as z:
        for run, cases in CASES.items():
            home = E/'results'/run
            manifest = json.loads((home/'run.json').read_text())
            assert manifest['status']=='completed'
            z.write(home/'run.json',run+'/run.json')
            for path in (home/'raw').rglob('*'):
                if not path.is_file() or path.name not in {'stats.json','groups.csv','receipt.json',
                        'launches.csv','snapshots.csv','moves.csv','plan0.txt','plan1.txt','inputs.json'}:
                    continue
                assert digest(path.read_bytes())==manifest['raw_sha256'][str(path.relative_to(ROOT))]
                z.write(path,str(path.relative_to(home.parent)))
        for name in ('cost.csv','triggers.csv','trials.csv'):
            path = E/'results/gpu-002/raw'/name
            z.write(path,'gpu-002/raw/'+name)
        z.write(E/'results/gpu-002/run.json','gpu-002/run.json')
        for name in ('configs/protocol.md','configs/maintenance.md','configs/sources.md','code/report.py'):
            z.write(E/name,name)

def analyze(archive):
    with ZipFile(archive) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        for run in (*CASES,'gpu-002'):
            m=json.loads(z.read(run+'/run.json'))
            assert m['run_id']==run and m['status']=='completed' and m['exit_code']==0
            for key in z.namelist():
                if key.startswith(run+'/raw/'):
                    checksum=m['raw_sha256']['experiments/E040_sg3-sustain/results/'+key]
                    if digest(z.read(key))!=checksum:raise ValueError(key)
        for run,cases in CASES.items():
            for case in cases:
                for rep in range(2):
                    root=f'{run}/raw/{case}-r{rep}/'
                    stats=json.loads(z.read(root+'stats.json'))
                    rows=list(csv.DictReader(io.StringIO(z.read(root+'groups.csv').decode())))
                    assert len(rows)==32 and sum(int(r['pages']) for r in rows)==N
                    assert stats['rep']==rep and stats['drained'] and stats['cq_retired']==stats['delivered']==N
                    assert stats['parallel']*256>=stats['peak_arb']>0 and stats['peak_qd']<=20000
                    assert all((int(r['batch']),int(r['group']))==divmod(i,2) for i,r in enumerate(rows))
                    latency=[(int(r['end'])-int(r['admit']))/3e9 for r in rows[1::2]]
                    end=int(rows[-1]['end'])
                    assert end==stats['wall_ticks']
                    finish=stats.get('drain_ticks',end)
                    if run=='refresh-001':
                        assert stats['maintenance']==case
                        phases=list(csv.DictReader(io.StringIO(z.read(root+'moves.csv').decode())))
                        releases=[int(r['ps'])*3 for r in phases if r['stage']=='free']
                        written=[r for r in phases if r['stage']=='program']
                        assert len(releases)==stats['moves']==(0 if case=='meta' else 10)
                        assert finish==max([end,*releases])
                        assert sum(x>end for x in releases)==stats['backlog']
                        assert sum(int(r['ps'])*3>end for r in written)*stats['width']==stats['pending_programs']
                        assert len(written)*stats['width']==stats['maintenance_pages']==stats['moves']*2048
                    yield dict(case=case,rep=rep,ticks=end,drain_ticks=finish,qps=1024*SCALE/end,
                               drained_qps=1024*SCALE/finish,mean_ms=sum(latency)/16,max_ms=max(latency),
                               slack_us=(1024/38000-end/SCALE)*1e6,wait_ms=sum(int(r['wait']) for r in rows)/3e9,
                               peak_issue_Mpps=stats['issue_1us'],peak_ack_Mpps=stats['ack_1us'],
                               moves=stats.get('moves',0),unfinished=stats.get('backlog',0),
                               pending_pages=stats.get('pending_programs',0),remapped=stats.get('remapped',0),
                               old_refs=stats.get('old_at_commit',0),die_work_ms=stats.get('die_work_ps',0)/1e9,
                               timing_pass=end*38000<=1024*SCALE and sum(latency)<=160)

def write(target, archive):
    target.mkdir()
    if archive is None:
        archive=target/'ledgers.zip'
        pack(archive)
    rows=list(analyze(archive))
    with (target/'summary.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    pooled={}
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert a['case']==b['case'] and (a['rep'],b['rep'])==(0,1)
        q=2048*SCALE/(a['ticks']+b['ticks'])
        drained=2048*SCALE/(a['drain_ticks']+b['drain_ticks'])
        pooled[a['case']]=dict(qps=q,drained_qps=drained,meets_both_front_timings=a['timing_pass'] and b['timing_pass'])
        print(f"{a['case']:8}  {a['qps']:10.2f}  {b['qps']:10.2f}  pooled {q:10.2f}  drain {drained:10.2f}")
    (target/'pooled.json').write_text(json.dumps(dict(sha256=digest(archive.read_bytes()),cases=pooled),indent=2)+'\n')

if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    write(a.output,a.archive)
