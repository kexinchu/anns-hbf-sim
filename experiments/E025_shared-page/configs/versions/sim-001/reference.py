"""T072. Independent shared physical-page replay and zero-threshold attribution."""
import os,sys
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[var]='1'
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import csv,ctypes as ct,fcntl,hashlib,json,platform,shlex,shutil,subprocess,tempfile,time,traceback
import numpy as np

E=Path('experiments/E025_shared-page')
P=E.parent/'E023_page-prune'
S=Path('build/tier30/spann')
SRC=E/'code/reference.py';CPP=E/'code/reference.cpp'
LOCK='/tmp/anns-e025-ref.lock'
CMD=['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-Wall','-Wextra','-Werror','-fPIC','-shared',str(CPP)]
UNIT=E/'code/ref_unit.py'
OLD=E.parent/'E024_block-layout/results/ref-001/run.json'
BASIS=P/'results/index-003/raw/basis.npy'
ORACLE=P/'verification/oracle.npz'
FIX=E.parent/'E016_batch-flow/results/gpu-001/raw'
TUPLES=E.parent/'E004_single-copy-layout/results/layout-001/raw/input-sha256.json'
VER=P/'verification/ref.py'
COLUMNS='pages rows records span_rows query_pages query_rows shared_queries shared_lists overlap_pages query_list_pages'.split()
QCOLUMNS='query_pages query_rows records exclusive_pages'.split()
MODES=['base','owners','box','fine','box_normal','fine_normal']
COHORTS=['all','ordinary','zero']
N=30_000_000
GRAIN=524288
CONFIG=dict(rows=N,postings=82_527_928,batch=64,window=2,records=2048,queries_per_pass=1024,
    modes=MODES,cohorts=COHORTS,layout='E004 tuple-slot',capacity=2*GRAIN,slab=GRAIN,
    guard=.0001,eps2=.0001,gram=1.0001,seed_rank=10,
    logic='Keep unless max(0,sqrt(sum)-error-guard)^2 > (tau+eps2)*gram. No zero-threshold test in _normal modes. No final answer or exact distance input to decisions.',
    box='physical 4-row PCA96 envelope with floor bins, signed, /256, low -128 maps to -2, high 127 maps to 2, otherwise upper edge +1 bin. FP32 FMA reduction over 32 lanes.',
    fine='physical 4-row PCA96 E023 INT4 codes with per-row error. FP32 FMA, each lane d mod 8.',
    cohorts_definition='Positive initial tau => ordinary, tau == 0 => zero. Per-cohort unions retain the original B64 batch boundaries. overlap_pages counts surviving pages shared by both cohorts. shared_lists counts pages with >=2 distinct head IDs. query_list_pages counts distinct (query,head ID,page) tuples.',
    encoding='counts.csv covers all queries, SHA-256 over original ascending active slots per slab including zeros. Page ID i32, physical row mask u8, surviving posting count u16, little endian. Per-query q is offset over two 1024-entry passes.')
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def log(*s):print(round(time.monotonic()-start,3),*s,flush=True)
def ptr(arr):
    assert all(a.flags.c_contiguous for a in arr)
    return [a.ctypes.data for a in arr]
def table(out,name,arr):
    with (out/name).open('x',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(arr[0]));wr.writeheader();wr.writerows(arr)

def compute(out,index):
    sys.path.insert(0,str(VER.parent))
    import ref
    post=ref.post;off=ref.off.astype('i4')
    assert len(post)==off[-1]==CONFIG['postings']
    pos=ref.poses(post,off)
    box=np.memmap(index/'box.i8','i1','r')
    page=np.memmap(index/'page.bin','u1','r')
    assert len(box)==N//4*192 and len(page)==N*56
    basis=np.ascontiguousarray(np.load(BASIS),'<f4')
    assert basis.shape==(96,512)
    src=np.load(ORACLE)
    assert np.array_equal(src['heads'][:,:10],ref.unpack(src['seed']))
    assert np.array_equal(ref.frozen,src['final'].astype('i4'))
    tau=np.ascontiguousarray(ref.unpack(src['seed'][:,9]),'<f4')
    zero=np.flatnonzero(tau==0)
    assert list(zero)==[471,952,1495,1976] and np.all(tau>=0)
    assert np.array_equal(ref.q[471],ref.q[952])
    hits=ref.hits(src['final']).reshape(2,1024).sum(1)
    assert list(hits)==[9735,9735]
    active=np.ascontiguousarray(ref.on,dtype='u1')
    rank=np.ascontiguousarray(ref.h,dtype='<u4')
    assert rank.shape==active.shape==(2048,35)
    assert np.all(np.diff(np.sort(rank.astype('i8'),axis=1),axis=1)>0)
    loc=np.r_[0,np.cumsum((np.diff(off)[rank]*active).sum(1))]
    wins=np.unpackbits(src['seed_candidates'],count=int(loc[-1]),bitorder='little')
    assert len(wins)==loc[-1]==80_870_579 and wins.sum()==5_936_790
    page_counts=ref.trace[ref.ix,13].astype('i8')
    cuts=np.r_[0,page_counts.cumsum()]
    assert len(page_counts)==32 and GRAIN<page_counts.min()<=page_counts.max()<=2*GRAIN
    log('positions and seed verified',digest(pos),'slots',cuts[-1])
    width=np.asarray([0]+[x.bit_length()-(x&-x).bit_length()+1 for x in range(1,16)],'u1')
    with tempfile.TemporaryDirectory(dir=out) as td:
        from ref_unit import check
        check(Path(td),CPP,CMD)
        log('unit PASS, 4 synthetic slots with 2 slabs')
        so=Path(td)/'ref.so'
        subprocess.run(CMD+['-o',str(so)],env={**os.environ,'TMPDIR':td},check=True)
        lib=ct.CDLL(str(so.resolve()))
        fn=lib.evaluate;fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*17;fn.restype=None
        def process(b):
            i=ref.ix[b];p=ref.pages(i);n=len(p)
            assert n==page_counts[b] and np.all(np.diff(p)>0)
            lookup=np.full(N//4,-1,dtype='<i4');lookup[p]=np.arange(n,dtype='i4')
            qs=slice(64*b,64*b+64);qs0=slice(64*(b%16),64*(b%16+1))
            lo,hi=loc[qs.start],loc[qs.stop]
            mask=np.zeros((len(MODES),n),'u1')
            cnt=np.zeros((len(MODES),n),'<u2')
            sums=np.zeros((len(MODES),2,len(COHORTS),len(COLUMNS)),'<i8')
            individual=np.zeros((len(MODES),64,len(QCOLUMNS)),'<i8')
            args=[p,lookup,pos,post,off,rank[qs],active[qs],tau[qs],ref.q[qs0],basis,page,box,wins[lo:hi],mask,cnt,sums,individual]
            fn(n,int(hi-lo),*ptr(args))
            assert (mask[0]>0).all() and (mask<=15).all() and np.array_equal(mask==0,cnt==0)
            for k,l in [(2,4),(3,5),(4,0),(5,0)]:
                assert np.all(cnt[k]<=cnt[l]) and not np.any(mask[k]&~mask[l])
            for a in [mask,cnt,sums,individual]:assert np.array_equal(a[0],a[1])
            assert int(cnt[0].sum())==hi-lo and int(np.bitwise_count(mask[0]).sum())==ref.trace[i,21]
            sections=[slice(0,GRAIN),slice(GRAIN,n)]
            ph=[digest(p[s]) for s in sections]
            rows=[];cohorts=[];queries=[]
            for k,mode in enumerate(MODES):
                for j,sl in enumerate(sections):
                    a=mask[k,sl];r=cnt[k,sl]
                    key=dict(b=b,i=int(i),mode=mode,j=j)
                    val=dict(zip(COLUMNS,map(int,sums[k,j,0])))
                    assert (val['pages'],val['rows'],val['records'],val['span_rows'])==(
                       np.count_nonzero(a),np.bitwise_count(a).sum(),r.sum(),width[a].sum())
                    assert val['pages']==int(sums[k,j,1:,0].sum())-val['overlap_pages']
                    assert (sums[k,j,:,8]==val['overlap_pages']).all()
                    rows.append(dict(**key,orig_pages=len(a),**val,page_sha=ph[j],masks_sha=digest(a),refs_sha=digest(r)))
                    for c,name in enumerate(COHORTS):
                        cohorts.append(dict(**key,cohort=name,**dict(zip(COLUMNS,map(int,sums[k,j,c])))))
                for t,e in enumerate(tau[qs]):
                    queries.append(dict(b=b,mode=mode,q=b*64+t,cohort='ordinary' if e>0 else 'zero',
                                        tau=float(e),**dict(zip(QCOLUMNS,map(int,individual[k,t])))))
            return rows,cohorts,queries
        counts=[];cohorts=[];queries=[]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for b,(rr,cc,qq) in enumerate(pool.map(process,range(32))):
                counts.extend(rr);cohorts.extend(cc);queries.extend(qq)
                if b%4==3:log('checked',b+1,'batches')
    totals=[]
    for mode in MODES:
        for cohort in COHORTS:
            rs=[r for r in cohorts if r['mode']==mode and r['cohort']==cohort]
            qs=[r for r in queries if r['mode']==mode and (cohort=='all' or cohort==r['cohort'])]
            vals={k:sum(r[k] for r in rs) for k in COLUMNS}
            for k in ('query_pages','query_rows','records'):assert vals[k]==sum(q[k] for q in qs)
            assert vals['pages']<=vals['query_pages']<=vals['query_list_pages']<=vals['records']
            if mode=='base' and cohort=='all':
                assert [vals[k] for k in COLUMNS[:4]]==[31143678,68008274,80870579,69260084]
                assert vals['query_rows']==80870579-9397576
            totals.append(dict(mode=mode,cohort=cohort,queries=len(qs),**vals))
            log(mode,cohort,vals['pages'],vals['records'])
    for name,rows in [('counts.csv',counts),('cohorts.csv',cohorts),('totals.csv',totals),('queries.csv',queries)]:
        table(out,name,rows)
    write(out/'summary.json',dict(old_position_sha=digest(pos),oracle_hits=list(map(int,hits)),true_candidates=int(wins.sum()),
          cuts=cuts.tolist(),initial_page_counts=page_counts.tolist(),zero_threshold_indices=list(map(int,zero)),
          zero_embedding_sha=digest(ref.q[471]),checked_full_decisions=2*len(wins),slab_rows=len(counts)))

def main():
    rid,index_id=sys.argv[1:3]
    run=E/'results'/rid
    record=run/'run.json';out=run/'raw'
    index=E/'results'/index_id/'raw'
    if sys.argv[3:]==['worker']:
        assert json.loads(record.read_text())['status']=='running'
        compute(out,index)
        return
    desc=json.loads(record.read_text())
    assert desc['status']=='pending' and not any(out.iterdir())
    idesc=json.loads((index.parent/'run.json').read_text())
    assert idesc['status']=='completed' and idesc['exit_code']==0
    with open(LOCK,'a') as reservation:
        fcntl.flock(reservation,fcntl.LOCK_EX)
        assert json.loads(record.read_text())['status']=='pending'
        snap=E/'configs/versions'/rid
        snap.mkdir(parents=True,exist_ok=False)
        for p in [SRC,CPP,UNIT]:shutil.copyfile(p,snap/p.name)
        config=out/'settings.json';write(config,CONFIG)
        command='.venv/bin/python -B '+shlex.join([str(SRC),rid,index_id])
        files=[index/'page.bin',index/'box.i8',index/'summary.json']
        inputs=[config,OLD,index.parent/'run.json',*files,BASIS,ORACLE,TUPLES,FIX/'trace.npz',FIX/'pages.i32',
            S/'directory.npz',S/'posting_ids.i32',S/'staged/p35.npz',
            Path('build/laion-ivf/graph-v1/query.npy'),Path('build/laion-ivf/scale/data/30m.gt.npy')]
        desc.update(status='running',started_at=now(),working_directory=str(Path.cwd()),command=command,
            environment=dict(host=platform.platform(),python=sys.version,numpy=np.__version__,threads=2,lock=LOCK,
                compiler=subprocess.getoutput('g++ --version').splitlines()[0],build=CMD),
            source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                sha256={str(p):sha(p) for p in [SRC,CPP,VER,UNIT,snap/SRC.name,snap/CPP.name,snap/UNIT.name]}),
            config_paths=[str(config)],dataset=dict(name='LAION 30M p35 E023 seed and packed full-distance oracle, E004 physical pages'),
            notes='CPU only, no timing claims. E023 winning bits and final keys validate survival only. Both repeats have the same 1024 query inputs.')
        write(record,desc)
        with (out/'stdout.log').open('x') as f:
            try:
                hashes={str(p):sha(p) for p in inputs}
                for p in files:assert hashes[str(p)]==idesc['raw_sha256'][str(p)]
                assert hashes[str(BASIS)]==json.loads((BASIS.parent.parent/'run.json').read_text())['raw_sha256'][str(BASIS)]
                old=json.loads(OLD.read_text())['dataset']['sha256']
                for p in inputs:
                    if str(p) in old:assert old[str(p)]==hashes[str(p)]
                desc['dataset']['sha256']=hashes
                write(record,desc)
                rc=subprocess.run([sys.executable,'-B',str(SRC),rid,index_id,'worker'],stdout=f,stderr=subprocess.STDOUT).returncode
            except Exception:
                traceback.print_exc(file=f);rc=1
        dig={str(p):sha(p) for p in sorted(out.iterdir()) if p.is_file()}
        desc.update(status='completed' if rc==0 else 'failed',finished_at=now(),exit_code=rc,raw_paths=list(dig),raw_sha256=dig)
        write(record,desc)
        print((out/'stdout.log').read_text()[-2000:]);sys.exit(rc)
if __name__=='__main__':
    start=time.monotonic()
    main()
