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
SRC=E/'code/route.py';CPP=SRC.with_suffix('.cpp')
CFG=E/'configs/grid.json';cfg=json.loads(CFG.read_text())
LOCK='/tmp/anns-e026-route.lock'
CMD=['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-Wall','-Wextra','-Werror','-fPIC','-shared',str(CPP)]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def table(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ptr(*arr):
    assert all(x.flags.c_contiguous for x in arr)
    return [x.ctypes.data for x in arr]
def run(out):
    sys.path.insert(0,str(VER))
    import ref
    z=np.load(VER/'oracle.npz')
    head=np.ascontiguousarray(z['heads'],'f4');tau=head[:,9].copy()
    assert np.array_equal(head[:,:10],ref.unpack(z['seed']))
    assert np.array_equal(ref.frozen,z['final'].astype('i4'))
    assert (ref.hits(z['final']).reshape(2,-1).sum(1)==9735).all()
    assert np.all(np.diff(head,axis=1)>=0)
    cap=head[:,:1]*np.float32(1.8)
    rank=np.ascontiguousarray(ref.h,'u4')
    off=ref.off.astype('i4');pos=ref.poses(ref.post,off)
    active=np.ascontiguousarray(ref.on,'u1')
    assert np.array_equal(active,((head<=cap)|(cap<=.1))&(np.diff(off)[rank]>0))
    cuts=cfg['cuts'];assert cuts[-1]=='all'
    trigger=(1+np.searchsorted(np.array(cuts[:-1],dtype='f4'),tau)).astype('u1')
    assert np.flatnonzero(tau==0).tolist()==[471,952,1495,1976]
    loc=np.r_[0,np.cumsum((np.diff(off)[rank]*active).sum(1))]
    wins=np.unpackbits(z['seed_candidates'],count=int(loc[-1]),bitorder='little')
    assert len(wins)==80870579 and wins.sum()==5936790
    rad=np.memmap(INDEX/'radius.f16','<u2','r')
    assert len(rad)==off[-1] and np.max(rad)<0x7c00
    codes=np.memmap(INDEX/'index.bin','u1','r')
    assert len(codes)==30000000*56
    basis=np.ascontiguousarray(np.load(INDEX/'basis.npy'),'f4')
    assert basis.shape==(96,512)
    sorted_rad=np.empty_like(rad);order=np.empty_like(rad)
    work=np.zeros((2048,12),'i4');hist=np.zeros((32,19,3,16),'i8')
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        so=Path(tmp)/'route.so'
        subprocess.run(CMD+['-o',str(so)],check=True)
        lib=ct.CDLL(str(so.resolve()))
        lib.prepare.argtypes=[ct.c_int]+[ct.c_void_p]*4;lib.prepare.restype=None
        lib.prepare(len(off)-1,*ptr(off,rad,sorted_rad,order))
        lib.simulate.argtypes=[ct.c_int]*2+[ct.c_void_p]*17;lib.simulate.restype=None
        for b,i in enumerate(ref.ix):
            pg=ref.pages(i)
            slot=np.full(cfg['slots'],-1,'i4');slot[pg]=np.arange(len(pg),dtype='i4')
            a=b*64;r=slice(a,a+64);u=slice(a%1024,a%1024+64)
            lo,hi=loc[a],loc[a+64]
            lib.simulate(len(pg),int(hi-lo),*ptr(slot,pos,ref.post,off,rank[r],head[r],active[r],
                ref.q[u],basis,codes,rad,sorted_rad,order,wins[lo:hi],trigger[r],work[r],hist[b]))
            assert hist[b,0,0,0]==0 and (hist[b].sum(2)==len(pg)).all()
            assert (work[r,0]==active[r].sum(1)).all() and work[r,1].sum()==hi-lo
            assert work[r,2].sum()==wins[lo:hi].sum()
            if b%4==3:print('verified batches',b+1,flush=True)
    np.savez_compressed(out/'decisions.npz',hist=hist,work=work,tau=tau,trigger=trigger)
    labels=[('base','off')]+[(m,str(c)) for m in cfg['modes'] for c in cuts]
    pop=np.array([x.bit_count() for x in range(16)])
    width=np.array([0]+[x.bit_length()-(x&-x).bit_length()+1 for x in range(1,16)])
    rows=[]
    for b in range(32):
        for k,(mode,cut) in enumerate(labels):
            which=(k-1)//6 if k else 0
            for u,name in enumerate(cfg['cohorts']):
                ix=np.arange(64*b,64*(b+1))
                if u:ix=ix[(tau[ix]==0)==(u==2)]
                mask=trigger[ix]<=(1+(k-1)%6 if k else 0)
                w=work[ix];h=hist[b,k,u]
                rows.append(dict(b=b,mode=mode,cut=cut,cohort=name,queries=len(w),triggered=int(mask.sum()),
                    checks=int(w[mask,int(mode=='pca')].sum()),lists=int(w[:,0].sum()),
                    dropped_lists=int(w[mask,3+which].sum()),records=int(w[~mask,1].sum()+w[mask,6+which].sum()),
                    pages=int(h[1:].sum()),rows=int(h@pop),span_rows=int(h@width),viable=int(w[:,2].sum()),
                    partial_lists=int(w[mask,9+which].sum()),active_batches=int(mask.any())))
    totals=[]
    for m,c in labels:
        for name in cfg['cohorts']:
            subset=[r for r in rows if (r['mode'],r['cut'],r['cohort'])==(m,c,name)]
            assert len(subset)==32
            totals.append(dict(mode=m,cut=c,cohort=name,**{k:sum(r[k] for r in subset) for k in list(rows[0])[4:]}))
    by={(x['mode'],x['cut'],x['cohort']):x for x in totals}
    assert by['base','off','all']['pages']==31143678 and by['radial','all','all']['pages']==31086076
    assert by['pca','all','all']['pages']==31014852 and by['pca','all','ordinary']['pages']==31010716
    table(out/'summary.csv',totals);table(out/'batches.csv',rows)
    print('checked',len(totals),len(rows),int(wins.sum()),'viable refs, sorted index bytes',sorted_rad.nbytes+order.nbytes)
def now():return datetime.now(timezone.utc).isoformat()
if __name__=='__main__':
    rid=sys.argv[1];folder=E/'results'/rid;out=folder/'raw';record=folder/'run.json'
    if sys.argv[2:]==['worker']:
        run(out);sys.exit()
    with open(LOCK,'a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        info=json.loads(record.read_text())
        assert info['status']=='pending' and not any(out.iterdir())
        files=[SRC,CPP,CFG,VER/'ref.py']
        snap=E/'configs/versions'/rid;snap.mkdir(parents=True,exist_ok=False)
        for f in files[:3]:shutil.copyfile(f,snap/f.name)
        files.extend(sorted(snap.iterdir()))
        inputs=[S/'directory.npz',S/'posting_ids.i32',S/'staged/p35.npz',VER/'oracle.npz',
            INDEX/'basis.npy',INDEX/'index.bin',INDEX/'radius.f16',INDEX.parent/'run.json',
            FIX/'trace.npz',FIX/'pages.i32',E.parent/'E004_single-copy-layout/results/layout-001/raw/input-sha256.json',
            Path('build/laion-ivf/graph-v1/query.npy'),Path('build/laion-ivf/scale/data/30m.gt.npy')]
        info.update(status='running',environment=dict(host=platform.platform(),python=sys.version,numpy=np.__version__,lock=LOCK,
            threads=1,compiler=subprocess.getoutput('g++ --version').splitlines()[0],build=CMD),
            started_at=now(),working_directory=str(Path.cwd()),command=f'.venv/bin/python -B {SRC} {rid}',
            source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sha256={str(f):sha(f) for f in files}),
            dataset=dict(name='LAION 30M, SPANN p35 / E016, E023',sha256={}),config_paths=[str(CFG)],
            notes='CPU trace feasibility only. Threshold trigger is simulated using query-local retention levels. No performance timing.')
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
