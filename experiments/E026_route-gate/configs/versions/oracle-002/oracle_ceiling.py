"""T075. Full-information threshold ceiling on the E016 workload."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
from datetime import datetime,timezone
from contextlib import redirect_stdout,redirect_stderr
import csv,fcntl,hashlib,json,platform,shlex,shutil,subprocess,sys,time,traceback
import numpy as np
E=Path('experiments/E026_route-gate')
SOURCE=E/'code/oracle_ceiling.py'
REF=E.parent/'E023_page-prune/verification'
OLD=E.parent/'E025_shared-page/results/ref-001/run.json'
LOCK='/tmp/anns-e026-oracle.lock'
CFG=dict(task='T075',workload='E016 SPANN p35, frozen route, 2x1024',thresholds=['seed','first','final'],
    objective='How many physical reads could any whole-list rule save while keeping EVERY row with d²<=threshold? All thresholds use hindsight, none are online estimates.',
    controls='E025 per-cohort physical unions and all oracle-001 seed-empty list counts, threshold nesting.')
def now():return datetime.now(timezone.utc).isoformat()
def archive(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def compute(out):
    sys.path.insert(0,str(REF))
    import ref
    z=np.load(REF/'oracle.npz')
    zero=z['heads'][:,9]==0
    n=np.diff(ref.off)[ref.h]*ref.on
    assert n.sum()==80870579
    start=np.cumsum(n.reshape(-1),dtype='i8')[ref.on.ravel()]-n[ref.on].astype('i8')
    live=np.zeros((2048,35),'u1')
    masks=[]
    for i,stage in enumerate(CFG['thresholds']):
        bits=np.unpackbits(z[stage+'_candidates'],count=int(n.sum()),bitorder='little')
        keep=np.zeros_like(ref.on)
        keep[ref.on]=np.maximum.reduceat(bits,start)
        if masks:assert np.all(keep<=masks[-1])
        masks.append(keep)
        live[keep]|=1<<i
    assert [np.count_nonzero(ref.on[ix]&~masks[0][ix]) for ix in (~zero,zero)]==[274,96]
    page=ref.poses(ref.post,ref.off)[ref.post]>>2
    stats=np.zeros((32,3,3),'i8');base=np.zeros((32,3),'i8')
    slot=np.full(ref.M//4,-1,'i4')
    for b,i in enumerate(ref.ix):
        a=ref.pages(i)
        slot[a]=np.arange(len(a),dtype='i4')
        sink=np.zeros((2,len(a)),'u1')
        for q in range(b*64,b*64+64):
            for j in np.flatnonzero(ref.on[q]):
                h=ref.h[q,j]
                u=slot[page[ref.off[h]:ref.off[h+1]]]
                assert u.min()>=0
                sink[int(zero[q]),u]|=8|live[q,j]
        for c,mark in enumerate((sink[0],sink[1],sink[0]|sink[1])):
            base[b,c]=np.count_nonzero(mark&8)
            for m in range(3):stats[b,m,c]=np.count_nonzero(mark&(1<<m))
        slot[a]=-1
    assert base.sum(0).tolist()==[31079810,93464,31143678]
    rows=[]
    for j,m in enumerate(CFG['thresholds']):
        for c,(cohort,mask) in enumerate(zip(('ordinary','zero','all'),(~zero,zero,np.ones_like(zero)))):
            for r in (0,1,2):
                q=mask&(np.arange(2048)//1024==r) if r<2 else mask
                seg=slice(r*16,r*16+16) if r<2 else slice(None)
                deleted=ref.on[q]&~masks[j][q]
                a=int(base[seg,c].sum());z=int(stats[seg,j,c].sum())
                rows.append(dict(threshold=m,cohort=cohort,pass_id=str(r) if r<2 else 'both',
                    queries=int(q.sum()),affected=int(deleted.any(1).sum()),lists=int(ref.on[q].sum()),
                    skipped=int(deleted.sum()),records=int(n[q].sum()),skipped_records=int(n[q][deleted].sum()),
                    pages=a,saved=a-z,saved_pct=100*(a-z)/a))
            print(rows[-1],flush=True)
    table(out/'ceiling.csv',rows)
    np.savez_compressed(out/'ceiling.npz',live=live,stats=stats,base=base)

def main(rid):
    p=E/'results'/rid/'run.json';out=p.parent/'raw';meta=json.loads(p.read_text())
    assert meta['status']=='pending' and not any(out.iterdir())
    snap=E/'configs/versions'/rid
    snap.mkdir(parents=True,exist_ok=False);shutil.copy2(SOURCE,snap/SOURCE.name)
    cfg=out/'settings.json';archive(cfg,CFG)
    with open(LOCK,'a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        data=json.loads(OLD.read_text())['dataset']['sha256']
        inputs=[Path(k) for k in data if k.startswith(('build/','experiments/E004','experiments/E016','experiments/E023_page-prune/verification'))]
        meta.update(started_at=now(),status='running',working_directory=str(Path.cwd()),
          command='.venv/bin/python -B '+shlex.join([str(SOURCE),rid]),
          environment=dict(host=platform.platform(),python=sys.version,numpy=np.__version__,threads=1,lock=LOCK),
          source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            sha256={str(s):sha(s) for s in (SOURCE,snap/SOURCE.name,REF/'ref.py')}),
          dataset=dict(name='E016 SPANN p35 LAION 30M, E023 exact winner audit and E004 placement',sha256={}),
          config_paths=[str(cfg)],notes='Static CPU diagnostic. No measured throughput, no recall claims for lossy prefixes.')
        archive(p,meta)
        with (out/'stdout.log').open('x') as f,redirect_stdout(f),redirect_stderr(f):
            try:
                hashes={str(s):sha(s) for s in [*inputs,OLD,cfg]}
                meta['dataset']['sha256']=hashes
                assert all(hashes[str(s)]==data[str(s)] for s in inputs)
                assert sha(REF/'ref.py')==json.loads(OLD.read_text())['source_versions']['sha256'][str(REF/'ref.py')]
                compute(out);rc=0
            except Exception:traceback.print_exc();rc=1
        dig={str(s):sha(s) for s in sorted(out.iterdir())}
        meta.update(status='completed' if not rc else 'failed',exit_code=rc,finished_at=now(),raw_sha256=dig,raw_paths=list(dig))
        archive(p,meta)
        print((out/'stdout.log').read_text()[-1300:])
    return rc
if __name__=='__main__':sys.exit(main(sys.argv[1]))
