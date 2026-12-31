"""T067. Query-independent co-access and radial layout. Empty registered run required."""
from pathlib import Path
from datetime import datetime,timezone
import ctypes as ct, fcntl, hashlib, json, os, platform, shlex, subprocess, sys, tempfile, time, traceback
for x in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[x]='2'
import numpy as np
E=Path('experiments/E024_block-layout')
DB=Path('build/laion-ivf/scale/data/30m.f16')
S=Path('build/tier30/spann')
IMG=S/'posting.f16.img'
IDS=S/'posting_ids.i32'
HEADS=S/'index/SPTAGHeadVectors.bin'
DIR=S/'directory.npz'
R=E.parent/'E023_page-prune/results/index-003'
RAD=R/'raw/radius.f16'
OLD=E.parent/'E004_single-copy-layout/results/layout-001/raw/input-sha256.json'
SRC=E/'code/layout.py'
CPP=E/'code/layout.cpp'
LOCK='/tmp/anns-e024-layout.lock'
N=30_000_000
M=82_527_928
blocks=[1,2,4,8,16,32,64]
CONFIG=dict(rows=N,postings=M,block_pages=blocks,bands=8,dim_per_band=64,storage='eight uint8 in original posting order, min(255,floor(256*d)), upper at 255 is infinity',
            sort=['ascending 3-head tuple, missing=131071','FP16 radius to lowest head or +infinity','ascending ID'],
            pages=['lowest head of first row','FP16 primary radius of first row','ascending previous page ID'],abi='little-endian')
CMD=['g++','-O3','-std=c++17','-mavx2','-mf16c','-mfma','-fopenmp','-Wall','-Wextra','-Werror','-fPIC','-shared',str(CPP)]
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stat(p):
    s=p.stat()
    return [str(p),s.st_size,s.st_mtime_ns]
def write(p,a):p.write_text(json.dumps(a,indent=2)+'\n')
def elapsed():return round(time.monotonic()-start,3)
def log(*msg):print(elapsed(),*msg,flush=True)
def ptr(*arrays):
    assert all(x.flags.c_contiguous for x in arrays)
    return [x.ctypes.data for x in arrays]
def permute(ids,off,rad,out,summary):
    # Populate the 51-bit owner tuple and overwrite to leave the lowest head's radius.
    missing=(1<<51)-1
    sig=np.full(N,missing,'u8')
    r=np.full(N,np.inf,'<f2')
    for h in range(len(off)-2,-1,-1):
        a,b=off[h:h+2];v=ids[a:b]
        sig[v]=(sig[v]>>17) | np.uint64(h<<34)
        r[v]=rad[a:b]
    assert np.array_equal(sig==missing,np.isinf(r))
    summary['unassigned']=int((sig==missing).sum())
    log('owner tuples',summary['unassigned'],'unassigned')
    old=np.argsort(sig,kind='stable').astype('<i4')
    # FP16 positive radii have the same ordering as their unsigned bit patterns.
    before=np.lexsort((r.view('<u2'),sig)).astype('<i4')
    assert np.array_equal(sig[before],sig[old])
    summary['tuple_reordered_rows']=int((old!=before).sum())
    first=before[::4]
    order=np.lexsort((r[first].view('<u2'),sig[first]>>34)).astype('<i4')
    summary['reordered_pages']=int((order!=np.arange(N//4,dtype='i4')).sum())
    inverse=before.reshape(-1,4)[order].ravel()
    summary['changed_rows']=int((old!=inverse).sum())
    slot=np.empty(N,'i4');slot[inverse]=np.arange(N,dtype='i4')
    assert np.array_equal(slot[inverse],np.arange(N,dtype='i4'))
    summary['pos_sha256']=hashlib.sha256(slot).hexdigest()
    with (out/'inverse.i32').open('xb') as f:inverse.tofile(f)
    assert (out/'inverse.i32').stat().st_size==N*4
    log('inverse available',summary)
    pos=np.empty(N,'i4');pos[old]=np.arange(N,dtype='i4')
    assert hashlib.sha256(pos).hexdigest()==json.loads(OLD.read_text())['tuple-slot']
    return pos,slot
def perform(out,lib):
    d=np.load(DIR)
    off=d['record_offsets'].astype('<i8');pages=d['offsets'].astype('<i8')
    ids=np.memmap(IDS,'<i4','r')
    rad=np.memmap(RAD,'<f2','r')
    assert np.array_equal(np.diff(off),d['counts'])
    assert len(ids)==off[-1]==M==len(rad)
    assert ids.min()>=0 and ids.max()<N and np.isfinite(rad).all() and rad.min()>=0
    assert np.all(np.diff(off)*1028<=np.diff(pages)*4096)
    summary=dict(n=N,postings=M)
    old,new=permute(ids,off,rad,out,summary)
    fn=lib.group_counts
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*4;fn.restype=ct.c_int
    groups={}
    for name,index in [('old',old),('new',new)]:
        values=np.zeros(7,'i8')
        err=fn(len(off)-1,*ptr(off,ids,index,values))
        assert err==0 and 0<values[-1]<=values[0]<=M and (np.diff(values)<=0).all(),(name,err,values)
        groups[name]={str(b):int(v) for b,v in zip(blocks,values)}
        log(name,groups[name])
    assert groups['old']['1']==groups['new']['1']
    write(out/'groups.json',groups)
    del old,new,index
    summary['layout_seconds']=elapsed()
    img=np.memmap(IMG,'u1','r')
    heads=np.memmap(HEADS,'<f4','r',offset=8).reshape(-1,512).astype('<f2')
    assert len(img)==int(pages[-1])*4096 and len(heads)==len(off)-1
    with (out/'bands.u8').open('xb') as f:f.truncate(M*8)
    bands=np.memmap(out/'bands.u8','u1','r+',shape=(M,8))
    fn=lib.encode
    fn.argtypes=[ct.c_int]*2+[ct.c_void_p]*7;fn.restype=ct.c_int
    for j in range(0,len(heads),1024):
        end=min(j+1024,len(heads))
        err=fn(j,end,*ptr(pages,off,img,ids,heads,rad,bands))
        assert err==0,(j,err)
        if j%8192==0:log('bands',end,'heads',int(off[end]),'postings')
    bands.flush()
    summary['encode_seconds']=round(elapsed()-summary['layout_seconds'],3)
    summary['saturated_bins']=int(np.count_nonzero(bands==255))
    summary['all_ids_checked']=True
    summary['all_bins_checked_squared']=True
    summary['all_radii_abs_error_lt']=.003
    sample=np.flatnonzero(np.diff(off)>0)[::97]
    loc=off[sample]+d['counts'][sample]//2
    x=np.memmap(DB,'<f2','r',shape=(N,512))
    v=x[ids[loc]];h=heads[sample]
    assert np.array_equal(x[d['heads'][sample]],h)
    for j,k,u in zip(sample,loc,v):
        p=int(pages[j])*4096+int(k-off[j])*1028+4
        assert np.array_equal(img[p:p+1024].view('<f2'),u)
    dist=np.linalg.norm((v.astype('f8')-h.astype('f8')).reshape(-1,8,64),axis=2)
    assert np.array_equal(np.minimum(np.floor(dist*256),255).astype('u1'),bands[loc])
    summary.update(data_samples=len(sample),seconds=elapsed())
    write(out/'summary.json',summary);log('completed',summary)
if __name__=='__main__':
    rid=sys.argv[1]
    out=E/'results'/rid/'raw'
    m=out.parent/'run.json'
    with open(LOCK,'a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        info=json.loads(m.read_text())
        assert info['status']=='pending' and not any(out.iterdir())
        start=time.monotonic()
        cmd='.venv/bin/python -B '+str(SRC)+' '+shlex.quote(rid)
        cfg=out/'settings.json';write(cfg,CONFIG)
        stamp={str(p):sha(p) for p in [IDS,DIR,HEADS,RAD,R/'run.json',OLD]}
        info.update(status='running',started_at=now(),working_directory=str(Path.cwd()),command=cmd,
          environment=dict(host=platform.platform(),python=sys.version,numpy=np.__version__,threads=2,lock=LOCK,
                            compiler=subprocess.getoutput('g++ --version').splitlines()[0],compile_flags=CMD),
          source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sha256={str(p):sha(p) for p in [SRC,CPP]}),
          dataset=dict(name='LAION 30M FP16, SPANN original posting order, E023 radii',db=stat(DB),fixture=stat(IMG),sha256=stamp),
          config_paths=[str(cfg)],notes='No query inputs. FP16 files by size and mtime, cross-check E023 manifest, every posting ID and sampled data rows. Full metadata file hashes.')
        write(m,info)
        with (out/'stdout.log').open('x') as logf:
            sys.stdout=logf
            try:
                manifest=json.loads((R/'run.json').read_text())
                assert manifest['status']=='completed' and manifest['raw_sha256'][str(RAD)]==stamp[str(RAD)]
                assert manifest['dataset']['db']==stat(DB) and manifest['dataset']['fixture']==stat(IMG)
                for p in [DIR,IDS,HEADS]:assert manifest['dataset']['sha256'][str(p)]==stamp[str(p)]
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    obj=Path(tmp)/'layout.so'
                    subprocess.run(CMD+['-o',str(obj)],check=True,stderr=logf,env={**os.environ,'TMPDIR':tmp})
                    perform(out,ct.CDLL(str(obj)))
                rc=0
            except Exception:traceback.print_exc(file=logf);rc=1
            finally:sys.stdout=sys.__stdout__
        dig={str(p):sha(p) for p in sorted(out.iterdir()) if p.is_file()}
        info.update(status='completed' if rc==0 else 'failed',exit_code=rc,finished_at=now(),raw_paths=list(dig),raw_sha256=dig)
        write(m,info);print((out/'stdout.log').read_text()[-900:],flush=True)
        sys.exit(rc)
