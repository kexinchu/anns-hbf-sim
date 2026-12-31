"""T068. Recover sorted page sets, independently build block intervals and emit no-fee traces."""
import os,sys
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[var]='1'
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import csv,ctypes as ct,fcntl,hashlib,json,platform,shlex,subprocess,tempfile,time,traceback
import numpy as np

E=Path('experiments/E024_block-layout')
P=E.parent/'E023_page-prune'
S=Path('build/tier30/spann')
SRC=E/'code/reference.py';CPP=E/'code/reference.cpp'
LOCK='/tmp/anns-e024-ref.lock'
CMD=['g++','-std=c++17','-O3','-mf16c','-mfma','-Wall','-Wextra','-Werror','-fPIC','-shared',str(CPP)]
RAD=P/'results/index-003/raw/radius.f16'
ORACLE=P/'verification/oracle.npz'
FIX=E.parent/'E016_batch-flow/results/gpu-001/raw'
TUPLES=E.parent/'E004_single-copy-layout/results/layout-001/raw/input-sha256.json'
VER=P/'verification/ref.py'
COLUMNS='groups rejected radial_rejected band_rejected crossing_groups ideal_rejected radial_pages radial_records ideal_pages ideal_records'.split()
GRID=[0,1,2,4,8,16,32,64]
N=30_000_000
GRAIN=524288
CONFIG=dict(rows=N,postings=82_527_928,batch=64,window=2,queries=2048,unique_queries=1024,layouts=['old','new'],
    pages=GRID,capacity=2*GRAIN,slab=GRAIN,pivot_margin=.003,band_margin=.0001,eps2=.0001,seed_rank=10,
    split='one decision per query/list/physical block across both slabs. Group stats assigned to first slot',
    guard='reject if max(sq full interval gap, sum of 8 sq subspace interval gaps) > kth squared distance + eps2',
    encoding='layout.pages.i32, layout.mask.u8, layout.refs.u16 are sorted active slots in original batch order, little endian. delta.npz keys old_1, new_1 etc unsigned 64-bit global slot<<24 | refs<<8 | mask. Includes slots with changes in multiplicity only.',
    diagnostic='ideal: retain a group iff any full distance <= current threshold. Does not affect decisions.')
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def log(*s):print(round(time.monotonic()-start,3),*s,flush=True)
def ptr(arr):
    assert all(a.flags.c_contiguous for a in arr)
    return [a.ctypes.data for a in arr]
def expected_positions(post,off,rad,inv):
    # Rebuild E004, then use two stable radix passes for the pre-page order.
    missing=2**51-1
    sig=np.full(N,missing,'u8')
    r=np.full(N,0x7c00,'<u2')
    for h in range(len(off)-2,-1,-1):
        k=slice(off[h],off[h+1]);v=post[k]
        sig[v]=(sig[v]>>17)|np.uint64(h<<34)
        r[v]=rad[k]
    oldinv=np.argsort(sig,kind='stable').astype('i4')
    old=np.empty(N,'i4')
    old[oldinv]=np.arange(N,dtype='i4')
    assert digest(old)==json.loads(TUPLES.read_text())['tuple-slot']
    # The supplied new order must be a permutation of intact four-row pages
    # after stable sorting by the original 3-owner tuple, first radius and ID.
    by_r=np.argsort(r,kind='stable').astype('i4')
    pre=by_r[np.argsort(sig[by_r],kind='stable')]
    assert (sig[pre]==sig[oldinv]).all()
    slot=np.full(N,-1,'i4');slot[pre]=np.arange(N,dtype='i4')
    before=slot[inv].reshape(-1,4)
    assert np.all(before[:,0]%4==0) and np.all(np.diff(before,axis=1)==1)
    front=inv[::4]
    keys=((sig[front]>>34)<<39)|(r[front].astype('u8')<<23)|(before[:,0].astype('u8')>>2)
    assert (keys[1:]>keys[:-1]).all()
    new=np.full(N,-1,'i4');new[inv]=np.arange(N,dtype='i4')
    assert new.min()>=0 and np.array_equal(inv[new],np.arange(N,dtype='i4'))
    previous=(old[inv]>>2).reshape(-1,4)
    retained=int((previous.min(1)==previous.max(1)).sum())
    changed=dict(old_position_sha=digest(old),new_position_sha=digest(new),
                 changed_positions=int(np.count_nonzero(new!=old)),changed_page_id=int(np.count_nonzero((old>>2)!=(new>>2))),
                 pages_with_changed_members=N//4-retained,unassigned=int(np.count_nonzero(sig==missing)))
    return dict(old=old,new=new),changed

def compute(out,layout):
    sys.path.insert(0,str(VER.parent))
    import ref
    post=ref.post;off=ref.off.astype('i4')
    inv=np.memmap(layout/'inverse.i32','<i4','r')
    bands=np.memmap(layout/'bands.u8','u1','r')
    rad=np.memmap(RAD,'<u2','r')
    assert len(inv)==N and 0<=inv.min() and inv.max()<N
    assert len(post)==len(rad)==CONFIG['postings']==off[-1] and len(bands)==8*len(post)
    positions,change=expected_positions(post,off,rad,inv)
    log('layout checked',change)
    assert change['new_position_sha']==json.loads((layout/'summary.json').read_text())['pos_sha256']
    src=np.load(ORACLE)
    d2=np.ascontiguousarray(src['heads'],'f4')
    assert np.array_equal(d2[:,:10],ref.unpack(src['seed']))
    assert np.array_equal(ref.frozen,src['final'].astype('i4'))
    hits=ref.hits(src['final']).reshape(2,1024).sum(1)
    assert list(hits)==[9735,9735]
    ids,loc=ref.records()
    wins=np.unpackbits(src['seed_candidates'],count=len(ids),bitorder='little')
    assert len(ids)==80_870_579 and wins.sum()==5936790
    active=np.ascontiguousarray(ref.on,dtype='u1')
    rank=np.ascontiguousarray(ref.h,dtype='<u4')
    head=np.fromfile(S/'index/SPTAGHeadVectors.bin','<f4',offset=8).reshape(-1,512).astype('f2').astype('f4')
    assert head.shape==(len(off)-1,512)
    page_counts=ref.trace[ref.ix,13].astype('i8')
    cuts=np.r_[0,page_counts.cumsum()]
    assert len(page_counts)==32 and GRAIN<page_counts.min()<=page_counts.max()<=2*GRAIN
    log('pre-filter min/max',page_counts.min(),page_counts.max(),cuts[-1])
    width=np.asarray([0]+[x.bit_length()-(x&-x).bit_length()+1 for x in range(1,16)],'u1')
    with tempfile.TemporaryDirectory(dir=out) as td:
        so=Path(td)/'ref.so'
        subprocess.run(CMD+['-o',str(so)],env={**os.environ,'TMPDIR':td},check=True)
        lib=ct.CDLL(str(so.resolve()))
        fn=lib.evaluate;fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*16;fn.restype=None
        def process(name):
            pos=positions[name]
            lookup=np.empty(N//4,dtype='i4')
            pages=np.empty(cuts[-1],dtype='<i4')
            masks=np.empty(cuts[-1],dtype='u1');refs=np.empty(cuts[-1],dtype='<u2')
            changes={name+'_'+str(p):[] for p in GRID[1:]}
            rows=[];hist=[]
            for b,i in enumerate(ref.ix):
                ix=slice(cuts[b],cuts[b+1]);n=page_counts[b]
                qs=slice(64*b,64*b+64);qs0=slice(64*(b%16),64*(b%16+1))
                lo,hi=loc[64*b],loc[64*b+64]
                p=np.unique(pos[ids[lo:hi]]>>2)
                assert len(p)==n and (np.diff(p)>0).all()
                if name=='old':assert np.array_equal(p,ref.pages(i))
                pages[ix]=p;lookup[p]=np.arange(n,dtype='i4')
                mask=np.zeros((len(GRID),n),'u1')
                cnt=np.zeros((len(GRID),n),'<u2')
                sums=np.zeros((len(GRID),2,len(COLUMNS)),'<i8')
                args=[p,lookup,pos,post,off,rad,bands,ref.q[qs0],head,rank[qs],active[qs],d2[qs],wins[lo:hi],mask,cnt,sums]
                fn(int(n),int(hi-lo),*ptr(args))
                assert (mask[0]>0).all() and (mask<=15).all() and np.array_equal(mask==0,cnt==0)
                assert (cnt[1:]<=cnt[0]).all() and (cnt[1:-1]<=cnt[2:]).all()
                assert (mask[1:]&~mask[0]==0).all() and (mask[1:-1]&~mask[2:]==0).all()
                assert int(cnt[0].sum())==hi-lo and int(np.bitwise_count(mask[0]).sum())==ref.trace[i,21]
                masks[ix]=mask[0];refs[ix]=cnt[0]
                hist.append(np.bincount(mask[0],minlength=16))
                sections=[slice(0,GRAIN),slice(GRAIN,n)]
                ph=[digest(p[s]) for s in sections]
                for k,pages_per in enumerate(GRID):
                    m=mask[k];v=cnt[k]
                    if k:
                        diff=np.flatnonzero((m!=mask[0])|(v!=cnt[0]))
                        x=((diff+cuts[b]).astype('u8')<<24)|(v[diff].astype('u8')<<8)|m[diff]
                        assert np.array_equal((x>>24).astype('i8')-cuts[b],diff)
                        assert np.array_equal((x>>8).astype('u2'),v[diff]) and np.array_equal(x.astype('u1'),m[diff])
                        changes[name+'_'+str(pages_per)].append(x)
                    for j,sl in enumerate(sections):
                        a=m[sl];r=v[sl]
                        row=dict(layout=name,p=pages_per,b=b,i=int(i),j=j,orig_pages=len(a),pages=np.count_nonzero(a),
                                 rows=int(np.bitwise_count(a).sum()),records=int(r.sum()),span_rows=int(width[a].sum()))
                        row.update(zip(COLUMNS,map(int,sums[k,j])))
                        row.update(page_sha=ph[j],masks_sha=digest(a),refs_sha=digest(r))
                        assert row['ideal_pages']<=row['pages']<=row['radial_pages']<=len(a)
                        assert row['ideal_records']<=row['records']<=row['radial_records']
                        assert row['groups']>=row['ideal_rejected']>=row['rejected']>=max(row['radial_rejected'],row['band_rejected'])
                        rows.append(row)
                if b%4==3:log(name,b+1,'batches')
            return rows,np.array(hist),pages,masks,refs,{k:np.concatenate(v) for k,v in changes.items()}
        with ThreadPoolExecutor(max_workers=2) as pool:
            old,new=list(pool.map(process,['old','new']))
    assert np.array_equal(old[1],new[1])
    results=old[0]+new[0]
    assert len(results)==1024
    totals=[]
    for lname,pack in [('old',old),('new',new)]:
        for p in GRID:
            obs=[r for r in pack[0] if r['p']==p]
            vals={k:sum(r[k] for r in obs) for k in ('orig_pages','pages','rows','records','span_rows',*COLUMNS)}
            assert vals['orig_pages']==31_143_678
            if p==0:assert (vals['pages'],vals['rows'],vals['records'],vals['span_rows'])==(31143678,68008274,80870579,69260084)
            totals.append(dict(layout=lname,p=p,**vals))
            log(lname,p,vals['pages'],vals['records'],vals['groups'],vals['ideal_pages'])
        for filename,a in zip(['pages.i32','mask.u8','refs.u16'],pack[2:5]):
            with (out/(lname+'.'+filename)).open('xb') as f:a.tofile(f)
    for filename,arr in [('counts.csv',results),('totals.csv',totals)]:
        with (out/filename).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(arr[0]))
            writer.writeheader();writer.writerows(arr)
    with (out/'delta.npz').open('xb') as out_f:np.savez_compressed(out_f,**old[5],**new[5])
    write(out/'summary.json',dict(layout=change,oracle_hits=list(map(int,hits)),true_candidates=int(wins.sum()),
          cuts=cuts.tolist(),initial_page_counts=page_counts.tolist(),decisions=len(results),checked_actual_references=2*7*len(ids)))
    log('done',len(results),'slab records')

def main():
    rid,layout_id=sys.argv[1:3]
    run=E/'results'/rid
    record=run/'run.json';out=run/'raw'
    layout=E/'results'/layout_id/'raw'
    if sys.argv[3:]==['worker']:
        assert json.loads(record.read_text())['status']=='running'
        compute(out,layout)
        return
    desc=json.loads(record.read_text())
    assert desc['status']=='pending' and not any(out.iterdir())
    ldesc=json.loads((layout.parent/'run.json').read_text())
    assert ldesc['status']=='completed' and ldesc['exit_code']==0
    with open(LOCK,'a') as reservation:
        fcntl.flock(reservation,fcntl.LOCK_EX)
        assert json.loads(record.read_text())['status']=='pending'
        config=out/'settings.json';write(config,CONFIG)
        command='.venv/bin/python -B '+shlex.join([str(SRC),rid,layout_id])
        inputs=[config,layout.parent/'run.json',layout/'inverse.i32',layout/'bands.u8',layout/'summary.json',RAD,ORACLE,
            TUPLES,FIX/'trace.npz',FIX/'pages.i32',S/'directory.npz',S/'posting_ids.i32',S/'staged/p35.npz',
            S/'index/SPTAGHeadVectors.bin',Path('build/laion-ivf/graph-v1/query.npy'),Path('build/laion-ivf/scale/data/30m.gt.npy')]
        desc.update(status='running',started_at=now(),working_directory=str(Path.cwd()),command=command,
            environment=dict(host=platform.platform(),python=sys.version,numpy=np.__version__,threads=2,lock=LOCK,
                compiler=subprocess.getoutput('g++ --version').splitlines()[0],build=CMD),
            source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                sha256={str(p):sha(p) for p in [SRC,CPP,VER]}),
            config_paths=[str(config)],dataset=dict(name='LAION 30M p35 E023 seed and packed full-distance oracle, E024 layouts'),
            notes='CPU only. Group decisions use route head tau. E023 winning bits and final keys validate survival only.')
        write(record,desc)
        with (out/'stdout.log').open('x') as f:
            try:
                hashes={str(p):sha(p) for p in inputs}
                for p in [layout/'inverse.i32',layout/'bands.u8',layout/'summary.json']:
                    assert hashes[str(p)]==ldesc['raw_sha256'][str(p)]
                assert hashes[str(RAD)]==json.loads((RAD.parent.parent/'run.json').read_text())['raw_sha256'][str(RAD)]
                desc['dataset']['sha256']=hashes
                write(record,desc)
                rc=subprocess.run([sys.executable,'-B',str(SRC),rid,layout_id,'worker'],stdout=f,stderr=subprocess.STDOUT).returncode
            except Exception:
                traceback.print_exc(file=f);rc=1
        dig={str(p):sha(p) for p in sorted(out.iterdir()) if p.is_file()}
        desc.update(status='completed' if rc==0 else 'failed',finished_at=now(),exit_code=rc,raw_paths=list(dig),raw_sha256=dig)
        write(record,desc)
        print((out/'stdout.log').read_text()[-2000:]);sys.exit(rc)
if __name__=='__main__':
    start=time.monotonic()
    main()
