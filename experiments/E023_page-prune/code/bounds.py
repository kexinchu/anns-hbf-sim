"""T063: query-independent PCA96 and pivot radii. Run under the CPU lock."""
import ctypes,hashlib,json,os,platform,shlex,subprocess,sys,tempfile,time,traceback
from datetime import datetime,timezone
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[k]='2'
import numpy as np

E=Path('experiments/E023_page-prune')
BASE=Path('build/tier30/spann')
DB=Path('build/laion-ivf/scale/data/30m.f16')
IMG=BASE/'posting.f16.img'
DIR=BASE/'directory.npz'
IDS=BASE/'posting_ids.i32'
HEADS=BASE/'index/SPTAGHeadVectors.bin'
N,D,T,K=30_000_000,512,100_000,96
LOCK='/tmp/anns-e023-index.lock'
DT=np.dtype([('code','u1',(48,)),('scale','<f4'),('err','<f4')])
assert DT.itemsize==56 and DT.fields['err'][1]==52
CONFIG=dict(rows=N,dim=D,train_first=T,center_train=True,center_project=False,components=K,
            chunk_rows=16384,packing='even coordinate in low nibble, bias 8, scale at byte 48, err at 52',
            radius='FP16 L2 using FP16 heads and FP16 DB values, posting order',abi='little endian')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,data):
    p.write_text(json.dumps(data,indent=2)+'\n')
def stat(p):
    s=p.stat()
    return (str(p),s.st_size,s.st_mtime_ns)
def now():return datetime.now(timezone.utc).isoformat()
def elapsed():return round(time.monotonic()-start,3)
def log(*a):print(elapsed(),*a,flush=True)
def basis(x,out):
    y=x[:T].astype('f8')
    y-=y.mean(0)
    cov=y.T@y
    w,v=np.linalg.eigh(cov)
    B=np.ascontiguousarray(v[:,::-1][:,:K].T,'<f4')
    # Make signs independent of the eigensolver convention.
    B*=np.sign(B[np.arange(K),np.abs(B).argmax(axis=1)])[:,None]
    b=B.astype('f8')
    deviation=float(np.linalg.norm(b@b.T-np.eye(K),'fro'))
    assert deviation<1.e-5
    with (out/'basis.npy').open('xb') as file:np.save(file,B)
    log('fit complete',deviation)
    return b,dict(gram_frobenius_deviation=deviation,
                explained_variance=float(w[-K:].sum()/w.sum()))
def pca(x,out):
    B,summary=basis(x,out)
    step=CONFIG['chunk_rows'];n=0;total=mx=mnrm=0.
    h=hashlib.sha256()
    with (out/'index.bin').open('xb') as f:
        for a in range(0,N,step):
            src=x[a:a+step]
            h.update(src)
            xd=src.astype('f8')
            # Exact input half values and the archived FP32 basis in FP64.
            mnrm=max(mnrm,float(np.einsum('ij,ij->i',xd,xd).max()))
            proj=xd@B.T
            row=np.empty(len(src),DT)
            scale=(np.abs(proj).max(1)/7).astype('<f4')
            assert np.isfinite(scale).all()
            scale[scale==0]=1.
            row['scale']=scale
            c=np.rint(proj/scale[:,None])
            assert c.max()<=7 and c.min()>=-7
            proj-=c*scale[:,None]
            # A 1e-9 additive guard covers double dot and norm roundoff.
            err=np.sqrt(np.einsum('ij,ij->i',proj,proj))
            row['err']=np.nextafter((err+1.e-9).astype('<f4'),np.float32(np.inf))
            assert np.all(np.isfinite(row['err'])) and np.all(row['err']>=err+1.e-9)
            total+=float(err.sum());mx=max(mx,float(err.max()))
            code=(c+8).astype('u1')
            row['code']=code[:,0::2] | (code[:,1::2]<<4)
            f.write(row)
            n+=len(src)
            if a%(step*128)==0:log('PCA rows',n)
    assert n==N and mnrm<1.01 and (out/'index.bin').stat().st_size==N*56
    # Check the file ABI independently from unpacked input samples.
    stored=np.memmap(out/'index.bin',DT,'r')
    sel=np.linspace(0,N-1,2048,dtype='i8')
    z=stored[sel]
    un=np.empty((len(sel),K),'i4')
    un[:,::2]=z['code']&15;un[:,1::2]=z['code']>>4
    diff=x[sel].astype('f8')@B.T-(un-8)*z['scale'][:,None].astype('f8')
    assert np.all(np.linalg.norm(diff,axis=1)<=z['err'])
    summary.update(rows=n,max_norm2=mnrm,mean_l2_error=total/n,max_l2_error=mx,
                   checked_abi_rows=len(sel),database_sha256=h.hexdigest(),pca_seconds=elapsed())
    log('PCA complete',summary)
    return summary
# F16C conversion, vectorized Euclidean distances, contiguous reads. Use
# signed 64-bit byte offsets for 85 GB postings and validate every source ID.
SRC=r'''
#include <immintrin.h>
#include <stdint.h>
#include <cstring>
#include <cmath>
extern "C" int radii(int lo,int hi,const int64_t *off,const int64_t *rec,
 const unsigned char* img,const int* ids,const uint16_t* head,uint16_t* target){
 int bad=0;
 #pragma omp parallel for schedule(static) reduction(|:bad) num_threads(2)
 for(int j=lo;j<hi;j++){
   __m256 pivot[64];
   for(int c=0;c<64;c++)pivot[c]=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(head+512*j+8*c)));
   const auto *row=img+off[j]*4096;
   for(int64_t k=rec[j];k<rec[j+1];k++,row+=1028){
      int id;std::memcpy(&id,row,sizeof(id));if(id!=ids[k])bad|=1;
      __m256 s=_mm256_setzero_ps();
      for(int c=0;c<64;c++){
        __m256 v=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row+4+16*c)));
        __m256 d=_mm256_sub_ps(v,pivot[c]);
        s=_mm256_fmadd_ps(d,d,s);
      }
      float lane[8];_mm256_storeu_ps(lane,s);
      double t=0;for(float u:lane)t+=u;
      if(!(t>=0 && t<=4.1))bad|=2;
      target[k]=_cvtss_sh(float(std::sqrt(t)),_MM_FROUND_TO_NEAREST_INT);
   }
 }
 return bad;
}
'''
def triangles(x,out):
    t0=elapsed()
    z=np.load(DIR)
    off=z['offsets'].astype('i8');rec=z['record_offsets'].astype('i8')
    ids=np.memmap(IDS,'<i4','r');img=np.memmap(IMG,'u1','r')
    h=np.memmap(HEADS,'<f4','r',offset=8).reshape(-1,D).astype('<f2')
    assert len(ids)==rec[-1]==82527928 and len(img)==int(off[-1])*4096
    assert np.array_equal(np.diff(rec),z['counts']) and np.all(np.diff(rec)*1028<=np.diff(off)*4096)
    assert len(h)==len(off)-1
    assert np.isfinite(h).all() and np.linalg.norm(h.astype('f8'),axis=1).max()<1.01
    with (out/'radius.f16').open('xb') as f:f.truncate(len(ids)*2)
    radii=np.memmap(out/'radius.f16','<f2','r+')
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'radii.so'
        cmd=['g++','-O3','-std=c++17','-mavx2','-mfma','-mf16c','-fopenmp','-fPIC','-shared','-x','c++','-','-o',str(so)]
        subprocess.run(cmd,input=SRC.encode(),check=True)
        fn=ctypes.CDLL(str(so)).radii
        fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6;fn.restype=ctypes.c_int
        for a in range(0,len(h),1024):
            end=min(len(h),a+1024)
            # Two threads in each 1024-list window, both scanning forward.
            rc=fn(a,end,*(v.ctypes.data for v in (off,rec,img,ids,h,radii)))
            assert rc==0,(a,rc)
            if a%8192==0:log('radius heads',end,'postings',int(rec[end]))
    radii.flush()
    sample=np.flatnonzero(np.diff(rec)>0)[::101]
    loc=rec[sample]+np.diff(rec)[sample]//2
    vec=x[ids[loc]]
    pivot=x[z['heads'][sample]]
    assert np.array_equal(h[sample],pivot)
    for j,k,v in zip(sample,loc,vec):
        pos=int(off[j])*4096+int(k-rec[j])*1028+4
        assert np.array_equal(img[pos:pos+1024].view('<f2'),v)
    error=np.abs(np.linalg.norm(pivot.astype('f8')-vec.astype('f8'),axis=1)-radii[loc].astype('f8'))
    assert error.max()<.003
    summary=dict(postings=len(ids),all_ids_checked=True,sampled_postings=len(loc),
                 max_sample_radius_abs_error=float(error.max()),radius_seconds=elapsed()-t0)
    log('radii complete',summary)
    return summary
def perform(out):
    x=np.memmap(DB,'<f2','r').reshape(N,D)
    log('numpy',np.__version__,CONFIG)
    write(out/'settings.json',CONFIG)
    a=pca(x,out);write(out/'projection.json',a)
    b=triangles(x,out);write(out/'summary.json',dict(**a,**b))
if __name__=='__main__':
    start=time.monotonic()
    rid=sys.argv[1]
    out=E/'results'/rid/'raw'
    record=out.parent/'run.json'
    info=json.loads(record.read_text())
    src=E/'code/bounds.py'
    if len(sys.argv)==3 and sys.argv[2]=='worker':
        assert info["status"]=="running" and not (out/"settings.json").exists()
        perform(out)
    else:
        assert info["status"]=="pending" and not any(out.iterdir())
        import fcntl
        with open(LOCK,'a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            assert json.loads(record.read_text())['status']=='pending'
            command='.venv/bin/python -B '+str(src)+' '+shlex.quote(rid)
            # A single process under this lock performs numerical work.
            info.update(status='running',started_at=now(),working_directory=str(Path.cwd()),command=command,
               source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sha256={str(src):sha(src)}),
               environment=dict(host=platform.platform(),python=sys.version,numpy=np.__version__,threads=2,
                                compiler=subprocess.getoutput('g++ --version').splitlines()[0],lock=LOCK),
               dataset=dict(name='LAION 30M original FP16, SPANN posting order',fixture=stat(IMG),db=stat(DB),
                            sha256={str(p):sha(p) for p in [DIR,IDS,HEADS,BASE/'index.json']}),
               config_paths=[str(out/'settings.json')],notes='Static query-independent build. Only the FP16 image uses stat + sampled values + full ID check.')
            write(record,info)
            with (out/'stdout.log').open('x') as logf:
                try:rc=subprocess.run([sys.executable,'-B',str(src),rid,'worker'],stdout=logf,stderr=subprocess.STDOUT).returncode
                except Exception:traceback.print_exc(file=logf);rc=1
            dig={str(p):sha(p) for p in sorted(out.iterdir()) if p.is_file()}
            if (out/'projection.json').is_file():
                info['dataset']['sha256'][str(DB)]=json.loads((out/'projection.json').read_text())['database_sha256']
            info.update(status='completed' if rc==0 else 'failed',exit_code=rc,finished_at=now(),raw_paths=list(dig),raw_sha256=dig)
            write(record,info)
            print((out/'stdout.log').read_text()[-1200:])
            sys.exit(rc)
