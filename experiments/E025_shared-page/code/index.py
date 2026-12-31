"""T071. Build two alternative page representations for E004's frozen static layout."""
from datetime import datetime, timezone
from pathlib import Path
import fcntl, hashlib, json, os, platform, shlex, shutil, subprocess, sys, time, traceback
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key]='2'
import numpy as np

E=Path('experiments/E025_shared-page')
SRC=E/'code/index.py'
LOCK='/tmp/anns-e025-index.lock'
OLD=E.parent/'E004_single-copy-layout/results/layout-001/raw/input-sha256.json'
REF=E.parent/'E023_page-prune/results/index-003'
BASIS=REF/'raw/basis.npy'
CODES=REF/'raw/index.bin'
DB=Path('build/laion-ivf/scale/data/30m.f16')
DIR=Path('build/tier30/spann/directory.npz')
IDS=DIR.parent/'posting_ids.i32'
N,D,K=30_000_000,512,96
CFG=dict(task='T071',n=N,features=D,components=K,page_rows=4,projection_chunk=16384,pack_pages=65536,
         layout='E004 tuple-slot, original ID stable within a tuple',
         page='[N/4,4,14] little endian uint32, E023 index-003 row ABI in physical order',
         box='[N/4,2,96] signed int8, min and max over 4 rows of clip(floor(256*P*x),-128,127), FP64 accumulation',
         decode='lo == -128 ? -2 : lo/256, hi == 127 ? +2 : (hi+1)/256',
         inputs='no query or answer inputs, only DB, layout and PCA metadata',
         criterion='E004 placement and E023 input hashes match, permutation complete, intervals enclose all bins and sampled FP64 projections, sampled decoded row errors conservative')

def now():return datetime.now(timezone.utc).isoformat()
def log(*msg):print(round(time.monotonic()-t0,3),*msg,flush=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stat(p):return [str(p),p.stat().st_size,p.stat().st_mtime_ns]
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def order(summary):
    ids=np.memmap(IDS,'<i4','r')
    off=np.load(DIR)['record_offsets'].astype('<i8')
    assert off[0]==0 and off[-1]==len(ids)==82527928 and ids.min()>=0 and ids.max()<N
    sig=np.full(N,(1<<51)-1,'<u8')
    for h in range(len(off)-2,-1,-1):
        a,b=off[h:h+2]
        rows=ids[a:b]
        sig[rows]=(sig[rows]>>17)|np.uint64(h<<34)
    inverse=np.argsort(sig,kind='stable').astype('<i4')
    pos=np.empty(N,'<i4')
    pos[inverse]=np.arange(N,dtype='<i4')
    assert np.array_equal(pos[inverse],np.arange(N,dtype='<i4'))
    digest=hashlib.sha256(pos).hexdigest()
    assert digest==json.loads(OLD.read_text())['tuple-slot']
    summary.update(position_sha256=digest,inverse_sha256=hashlib.sha256(inverse).hexdigest())
    log('E004 permutation matches',digest)
    return inverse

def build(out,summary,expected_db):
    B=np.load(BASIS).astype('f8')
    gram=float(np.linalg.norm(B@B.T-np.eye(K),'fro'))
    assert B.shape==(K,D) and gram<1.e-5
    inv=order(summary)
    c=np.memmap(CODES,'<u4','r',shape=(N,14))
    step=4*CFG['pack_pages']
    with (out/'page.bin').open('xb') as f:
        for a in range(0,N,step):
            f.write(c[inv[a:a+step]])
    assert (out/'page.bin').stat().st_size==N*56
    log('row synopsis packed')
    bins=np.empty((N,K),'i1')
    x=np.memmap(DB,'<f2','r',shape=(N,D))
    h=hashlib.sha256()
    top=0.
    step_db=CFG['projection_chunk']
    for a in range(0,N,step_db):
        xx=x[a:a+step_db]
        h.update(xx)
        z=xx.astype('f8')@B.T
        # The ±2 endpoint guards cover all saturated coordinates. Check every coordinate.
        zmax=float(np.abs(z).max())
        assert zmax<2
        top=max(top,zmax)
        z*=256.
        np.floor(z,out=z)
        np.clip(z,-128,127,out=z)
        bins[a:a+len(z)]=z
        if a%(128*step_db)==0:log('projected rows',a+len(z))
    assert h.hexdigest()==expected_db
    log('full database hash matches',h.hexdigest())
    sat0=sat1=0
    with (out/'box.i8').open('xb') as f:
        for a in range(0,N,step):
            g=bins[inv[a:a+step]].reshape(-1,4,K)
            lo,hi=g.min(1),g.max(1)
            assert (lo[:,None,:]<=g).all() and (g<=hi[:,None,:]).all()
            sat0+=np.count_nonzero(lo==-128)
            sat1+=np.count_nonzero(hi==127)
            f.write(np.stack((lo,hi),axis=1))
    del bins
    assert (out/'box.i8').stat().st_size==N//4*192
    log('box synopsis packed')
    # Reopen files and check a deterministic, non-contiguous set including edge pages.
    pick=np.linspace(0,N//4-1,2048,dtype='<i8')
    ids=inv.reshape(-1,4)[pick].ravel()
    p=np.memmap(out/'page.bin','<u4','r',shape=(N//4,4,14))[pick].reshape(-1,14)
    assert np.array_equal(p,c[ids])
    proj=x[ids].astype('f8')@B.T
    raw=p.view('u1')[:,:48]
    coord=np.stack([raw & 15,raw >> 4],axis=2).reshape(-1,K).astype('f8')-8.
    err=np.linalg.norm(proj-coord*p.view('<f4')[:,12,None],axis=1)
    assert (err<=p.view('<f4')[:,13]).all()
    boxes=np.memmap(out/'box.i8','i1','r',shape=(N//4,2,K))[pick].astype('f8')
    lo=np.where(boxes[:,0]==-128,-2.,boxes[:,0]/256)
    hi=np.where(boxes[:,1]==127,2.,(boxes[:,1]+1)/256)
    u=proj.reshape(-1,4,K)
    assert (lo[:,None,:]<=u).all() and (u<=hi[:,None,:]).all()
    summary.update(pages=N//4,rows=N,gram_frobenius_deviation=gram,max_abs_coordinate=top,
                   saturated_lower=int(sat0),saturated_upper=int(sat1),database_sha256=h.hexdigest(),
                   interval_checks=N*K,sampled_pages=len(pick),max_sample_error=float(err.max()),
                   seconds=round(time.monotonic()-t0,3))
    save(out/'summary.json',summary)
    log('verified',summary)

def run(rid):
    global t0
    m=E/'results'/rid/'run.json'
    out=m.parent/'raw'
    with open(LOCK,'a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        info=json.loads(m.read_text())
        assert info['status']=='pending' and not any(out.iterdir())
        t0=time.monotonic()
        snap=E/'configs/versions'/rid
        snap.mkdir(parents=True,exist_ok=False)
        shutil.copyfile(SRC,snap/SRC.name)
        cfg=out/'settings.json'
        save(cfg,CFG)
        dig={}
        info.update(status='running',started_at=now(),working_directory=str(Path.cwd()),
          command='.venv/bin/python -B '+str(SRC)+' '+shlex.quote(rid),
          environment=dict(host=platform.platform(),python=sys.version,numpy=np.__version__,threads=2,lock=LOCK,
                           cpu=subprocess.getoutput("grep -m1 'model name' /proc/cpuinfo").split(':')[-1].strip()),
          source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                               sha256={str(p):sha(p) for p in [SRC,snap/SRC.name]}),
          dataset=dict(name='LAION 30M FP16, E004 tuple-slot, E023 PCA96 index-003',db=stat(DB),sha256=dig),
          config_paths=[str(cfg)],notes='Two alternative static indices. Query-independent CPU build, elapsed seconds for provenance only.')
        save(m,info)
        with (out/'stdout.log').open('x') as logf:
            sys.stdout=logf
            try:
                dig.update({str(p):sha(p) for p in [DIR,IDS,OLD,REF/'run.json',BASIS,CODES]})
                ref=json.loads((REF/'run.json').read_text())
                old=json.loads(OLD.read_text())
                assert ref['status']=='completed' and ref['dataset']['db']==stat(DB)
                for p in [DIR,IDS]:assert dig[str(p)]==old[str(p)]==ref['dataset']['sha256'][str(p)]
                for p in [BASIS,CODES]:assert dig[str(p)]==ref['raw_sha256'][str(p)]
                summary={}
                build(out,summary,ref['dataset']['sha256'][str(DB)])
                dig[str(DB)]=summary['database_sha256']
                rc=0
            except Exception:
                traceback.print_exc(file=logf)
                rc=1
            finally:sys.stdout=sys.__stdout__
        hashes={str(p):sha(p) for p in sorted(out.iterdir()) if p.is_file()}
        info.update(status='completed' if rc==0 else 'failed',finished_at=now(),exit_code=rc,raw_paths=list(hashes),raw_sha256=hashes)
        save(m,info)
        print((out/'stdout.log').read_text()[-1200:])
        sys.exit(rc)
if __name__=='__main__':run(sys.argv[1])
