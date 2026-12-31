"""E026. Route-only activation, using frozen head keys and candidate lists."""
from pathlib import Path
from datetime import datetime,timezone
import csv,ctypes as ct,fcntl,hashlib,json,os,platform,shutil,subprocess,sys,tempfile,traceback
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
E=Path('experiments/E026_route-gate')
P=E.parent/'E023_page-prune'
VER=P/'verification'
INDEX=P/'results/index-003/raw'
FIX=E.parent/'E016_batch-flow/results/gpu-001/raw'
S=Path('build/tier30/spann')
SRC=E/'code/tighten.py'
CFG=E/'configs/grid.json';cfg=json.loads(CFG.read_text())
LOCK='/tmp/anns-e026-tighten.lock'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def table(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(out):
    sys.path.insert(0,str(VER))
    import ref
    z=np.load(VER/'oracle.npz')
    d=z['heads'].astype('f8');tau=d[:,9].copy()
    assert np.array_equal(tau,ref.unpack(z['seed'])[:,9])
    end=ref.unpack(z['final'])[:,-1]
    off=ref.off.astype('i4')
    rad=np.memmap(INDEX/'radius.f16','<f2','r')
    r10=np.full(len(off)-1,np.inf,dtype='f2')
    for h in np.flatnonzero(np.diff(off)>=10):
        a,b=off[h:h+2]
        ix=np.argpartition(rad[a:b],9)[:10]
        assert len(np.unique(ref.post[a:b][ix]))==10
        r10[h]=rad[a:b][ix].max()
    # Active heads guarantee all ten supporting vectors are in this search.
    offer=(np.sqrt(d)+r10[ref.h].astype('f8')+.003)**2+.0001
    offer[~ref.on]=np.inf
    upper=np.minimum(tau[None,:],np.array([offer[:,0],offer.min(1)]))
    assert np.all(upper>=end)
    keep=upper<tau
    np.savez_compressed(out/'tight.npz',r10=r10,upper=upper,tau=tau)
    print('heads',len(r10),'bytes',r10.nbytes,'tightened',keep.sum(1),flush=True)
    pos=ref.poses(ref.post,off)
    page=pos[ref.post]//4
    loc=np.r_[0,np.cumsum((np.diff(off)[ref.h]*ref.on).sum(1))]
    viable=np.unpackbits(z['final_candidates'],count=int(loc[-1]),bitorder='little')
    # Masks for the unfiltered, nearest-head and active-head-set policies.
    masks=np.zeros((3,2,7500000),dtype=bool)
    counts=np.zeros((3,3),'i8');cost=np.zeros((2,2048,4),'i8')
    for b in range(32):
        masks.fill(0)
        for qi in range(64*b,64*b+64):
            c=int(tau[qi]==0);ptr=loc[qi]
            for j in np.flatnonzero(ref.on[qi]):
                h=ref.h[qi,j];a,z1=off[h:h+2];p=page[a:z1]
                masks[0,c,p]=True
                for k in range(2):
                    if not keep[k,qi]:
                        masks[k+1,c,p]=True
                        continue
                    lb=np.maximum(0.,np.abs(np.sqrt(d[qi,j])-rad[a:z1].astype('f8'))-.003)
                    drop=lb*lb>upper[k,qi]+.0001
                    n=int(drop.sum())
                    cost[k,qi]+=[int(n==len(p)),int(0<n<len(p)),n,int(viable[ptr:ptr+len(p)][drop].sum())]
                    masks[k+1,c,p[~drop]]=True
                ptr+=len(p)
            assert ptr==loc[qi+1]
        counts[:,0]+=(masks[:,0]|masks[:,1]).sum(1)
        counts[:,1:]+=masks.sum(2)
    assert counts[0].tolist()==[31143678,31079810,93464]
    result=[]
    for k,mode in enumerate(['nearest','active35']):
        for c,cohort in enumerate(cfg['cohorts']):
            select=[tau>=0,tau>0,tau==0][c]
            used=keep[k]&select
            whole,partial,records,misses=cost[k,select].sum(0)
            assert not misses
            result.append(dict(mode=mode,cohort=cohort,queries=select.sum(),triggered=used.sum(),
                batches=used.reshape(32,64).any(1).sum(),whole=whole,partial=partial,records=records,
                saved_pages=counts[0,c]-counts[k+1,c],pages_before=counts[0,c],misses=misses))
    table(out/'summary.csv',result)
    print(result)

def now():return datetime.now(timezone.utc).isoformat()
if __name__=='__main__':
    rid=sys.argv[1];folder=E/'results'/rid;out=folder/'raw';record=folder/'run.json'
    if sys.argv[2:]==['worker']:
        run(out);sys.exit()
    with open(LOCK,'a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        info=json.loads(record.read_text())
        assert info['status']=='pending' and not any(out.iterdir())
        files=[SRC,CFG,VER/'ref.py']
        snap=E/'configs/versions'/rid;snap.mkdir(parents=True,exist_ok=False)
        for f in files[:2]:shutil.copyfile(f,snap/f.name)
        files.extend(sorted(snap.iterdir()))
        inputs=[S/'directory.npz',S/'posting_ids.i32',S/'staged/p35.npz',VER/'oracle.npz',
            INDEX/'radius.f16',INDEX.parent/'run.json',
            FIX/'trace.npz',FIX/'pages.i32',E.parent/'E004_single-copy-layout/results/layout-001/raw/input-sha256.json',
            Path('build/laion-ivf/graph-v1/query.npy'),Path('build/laion-ivf/scale/data/30m.gt.npy')]
        info.update(status='running',environment=dict(host=platform.platform(),python=sys.version,numpy=np.__version__,lock=LOCK,
            threads=1),
            started_at=now(),working_directory=str(Path.cwd()),command=f'.venv/bin/python -B {SRC} {rid}',
            source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sha256={str(f):sha(f) for f in files}),
            dataset=dict(name='LAION 30M, SPANN p35 / E016, E023',sha256={}),config_paths=[str(CFG)],
            notes='CPU trace feasibility only. Secondary diagnostic: tighten the threshold with ten static posting witnesses per head. No performance timing.')
        save(record,info)
        with (out/'stdout.log').open('x') as f:
            try:
                inp={str(p):sha(p) for p in inputs}
                for p in inputs:
                    if p.parent in (INDEX,FIX):assert inp[str(p)]==json.loads((p.parent.parent/'run.json').read_text())['raw_sha256'][str(p)]
                info['dataset']['sha256']=inp;save(record,info)
                rc=subprocess.run([sys.executable,'-B',str(SRC),rid,'worker'],stdout=f,stderr=subprocess.STDOUT).returncode
            except Exception:traceback.print_exc(file=f);rc=1
        dig={str(p):sha(p) for p in sorted(out.iterdir())}
        info.update(status='completed' if rc==0 else 'failed',finished_at=now(),exit_code=rc,raw_paths=list(dig),raw_sha256=dig)
        save(record,info);print((out/'stdout.log').read_text()[-900:]);sys.exit(rc)
