"""E027. Per-request accounting for fixed B64/W2 ordered ranges."""
from pathlib import Path
from datetime import datetime,timezone
import csv,ctypes as ct,fcntl,hashlib,json,os,platform,shutil,subprocess,sys,traceback
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from instrument import combine
E=Path('experiments/E027_bandwidth-accounting')
S=E.parent/'E022_fused-pairs/results'
G=E.parent/'E025_shared-page/results/gpu-001/raw'
HEADER=E.parent/'E020_return-path/code/variable.hpp'
CLOCK=S/'confirm-001/raw/clock.cpp'
SERVICE=E.parent/'E021_software-feed/code/test_service.py'
CFG=E/'configs/grid.json'
cfg=json.loads(CFG.read_text())
LOCK='/tmp/anns-e027-replay.lock'
def stamp():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def table(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def describe(case,rep,st,meter,lines,meta,used):
    total=st.sum(0)
    ms,live,block,dry,full,area=total[:6]
    n=int(total[8]);wire=round(total[9]*3e9)
    m=meter.sum(0);assert m[0]==n and m[-1]==wire
    delays=m[[2,1,4,5,6,7]]/(n*3e6)
    residence=area*1000/n
    assert abs(residence-sum(delays))<1.e-7 and abs(ms-block-dry-full)<1.e-8
    row=dict(case=case,rep=rep,ms=ms,pages=n,useful_bytes=used,wire_bytes=wire,avg_qd=area/ms,
        live_pct=100*live/ms,full_pct=100*full/ms,blocked_pct=100*block/ms,dry_pct=100*dry/ms,
        residence_us=residence,bank_us=delays[0],sense_us=delays[1],link_queue_us=delays[2],
        link_tx_us=delays[3],rx_queue_us=delays[4],rx_write_us=delays[5],bank_conflicts_pct=100*m[3]/n,
        mean_sensing=n*.020/ms,wire_gbs=wire/ms/1e6,useful_gbs=used/ms/1e6)
    if not len(lines):
        row.update({k:'' for k in 'qps mean_ms p99_ms wall_us front_us score_us other_us wait_us contention_us'.split()})
    else:
        batches=len(meta);us=1000/batches
        lat=[lines[(lines[:,0]==i)&(lines[:,1]==1),10].item()-lines[lines[:,0]==i,2][0] for i in meta[:,0]]
        # front = route+issue+segment prep+window, other = CQ and merge/release.
        row.update(qps=batches*64*1000/ms,mean_ms=np.mean(lat),p99_ms=np.percentile(np.repeat(lat,64),99),
            wall_us=ms*us,front_us=meta[:,4].sum()*us,score_us=lines[:,16].sum()*us,
            other_us=(lines[:,8]-lines[:,7]+lines[:,10]-lines[:,9]).sum()*us,
            wait_us=lines[:,11].sum()*us,contention_us=lines[:,12].sum()*us)
        assert abs(sum(row[k+'_us'] for k in ['front','other','score','wait','contention'])-row['wall_us'])<1.e-5
    return row
def simulate(out):
    sys.path.insert(0,str(SERVICE.parent))
    from test_service import compile_engine,call,validate
    src=out/'clock.cpp'
    src.write_text(combine(CLOCK,HEADER))
    engine=compile_engine(src,out/'clock.so')
    lib=ct.CDLL(str((out/'clock.so').resolve()))
    lib.read_meter.argtypes=[ct.c_void_p];lib.reset_meter.argtypes=[ct.c_int]
    lib.supply.argtypes=[ct.c_int]+[ct.c_void_p]*3
    for fn in [lib.reset_meter,lib.read_meter,lib.supply]:fn.restype=None
    # Same shared object, hence the same thread-local counters.
    z=np.load(G/'trace.npz');cuts=z['cuts']
    assert list(z['modes'])[0]=='base' and len(cuts)==33
    pages=np.memmap(G/'old.pages.i32','<i4','r')
    mask=np.memmap(G/'masks.u8','u1','r')[:len(pages)]
    refs=np.memmap(G/'refs.u16','<u2','r')[:len(pages)].astype('i4')
    assert int(mask.min())>=1 and int(mask.max())<=15 and int(refs.sum())==80870579
    assert len(pages)==cuts[-1]==31143678
    span=np.array([0]+[i.bit_length()-(i&-i).bit_length()+1 for i in range(1,16)],'u1')[mask]
    assert span.sum()==69260084
    useful=np.array([int(np.bitwise_count(mask[cuts[j]:cuts[j+16]]).sum())*1024 for j in (0,16)])
    assert useful.sum()==68008274*1024
    rows=[];grid=[];timeline={}
    bills={(int(r['i']),int(r['j'])):int(r['scored']) for r in read(S/'confirm-001/raw/bills.csv')
           if r['path']=='span' and r['case']=='head'}
    for case in list(cfg['configs'])+cfg['diagnostics']:
        rid,key=cfg['configs'].get(case,cfg['configs']['head_span'])
        prior=S/rid/'raw'
        source=np.load(prior/'timeline.npz')
        original,=[r for r in read(prior/'grid.csv') if r['key']==key]
        meta=source[key+'_meta'].copy();work=source[key+'_work'].copy()
        assert np.array_equal(np.diff(cuts),meta[:,1]) and np.count_nonzero(meta[:,5:7])==0
        meta[:,3]=cuts[:-1]
        alone=case.startswith('supply')
        if 'faster' in case:
            # Deliberately optimistic: even the host and fixed fees are halved.
            # Preserve HBM floors against the deduplicated scoring count.
            meta[:,[4,7]]*=.5;work[:,:5]*=.5
            nr=np.array([bills[int(m[0]),j] for m in meta for j in range(2)])
            assert nr.sum()==71473003
            work[:,1]=np.maximum(work[:,1],nr*1040/4.8e9)
            work[:,4]=np.maximum(work[:,1],nr*1040/1.8e9)
        lanes=span if case.endswith('span') else np.full_like(span,4)
        logs=[];stats=[];meters=[]
        for rep in (0,1):
            a=rep*16;ix=slice(cuts[a],cuts[a+16])
            p=pages[ix];r=refs[ix];w=lanes[ix]
            m=meta[a:a+16];t=work[2*a:2*a+32]
            meter=np.zeros(8,dtype='i8');lib.reset_meter(int('nobank' in case))
            if alone:
                st=np.zeros(10,'f8')
                lib.supply(len(p),p.ctypes.data,w.ctypes.data,st.ctypes.data)
                log=np.empty((0,26))
            else:
                args=m,t,pages,r,w
                log,st=call(engine,cfg['grain'],2*cfg['grain'],2,args)
                validate(cfg['grain'],2*cfg['grain'],2,args,log,st)
            lib.read_meter(meter.ctypes.data)
            assert int(meter[0])==len(p) and meter[7]==int(w.sum())*1024
            assert bool(meter[2]==0)==('nobank' in case)
            rows.append(describe(case,rep,st[None,:],meter[None,:],log,m,int(useful[rep])))
            logs.append(log);stats.append(st);meters.append(meter)
        stats=np.array(stats);log=np.concatenate(logs);meters=np.array(meters)
        if case in cfg['configs']:
            np.testing.assert_array_equal(log,source[key])
            np.testing.assert_array_equal(stats,source[key+'_stat'])
        row=describe(case,'both',stats,meters,log,meta,int(useful.sum()))
        del row['rep']
        if case in cfg['configs']:
            for k in ['qps','mean_ms','p99_ms','wall_us','score_us','wait_us','contention_us','avg_qd','wire_gbs','useful_gbs']:
                assert abs(row[k]-float(original[k]))<1.e-5,(k,row[k],original[k])
        print(case,round(row['useful_gbs'],3),'GB/s',round(row['residence_us'],4),'us',flush=True)
        timeline.update({case:log,case+'_stat':stats,case+'_meter':meters})
        if not alone:timeline.update({case+'_meta':meta,case+'_work':work})
        grid.append(row)
    assert len(rows)==22
    table(out/'passes.csv',rows);table(out/'grid.csv',grid)
    np.savez_compressed(out/'timeline.npz',**timeline)
    print('PASS five exact clocks,',len(grid),'rows,',sum(r['pages'] for r in grid),'requests')
def launch(rid):
    folder=E/'results'/rid;out=folder/'raw';record=folder/'run.json'
    with open(LOCK,'a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        info=json.loads(record.read_text());assert info['status']=='pending' and not any(out.iterdir())
        files=[E/'code/replay.py',E/'code/instrument.py',CFG,HEADER,CLOCK,SERVICE]
        snap=E/'configs/versions'/rid;snap.mkdir(parents=True,exist_ok=False)
        for p in files[:3]:shutil.copyfile(p,snap/p.name)
        files.extend(sorted(snap.iterdir()))
        inputs=[G/k for k in ['old.pages.i32','masks.u8','refs.u16','trace.npz']]
        for k in ['parallel-001','confirm-001','repeat-001']:
            inputs.extend([S/k/'raw'/n for n in ['grid.csv','timeline.npz','bills.csv']])
        info.update(status='running',started_at=stamp(),command=f'.venv/bin/python -B {E}/code/replay.py {rid}',
            environment=dict(host=platform.platform(),python=sys.version,numpy=np.__version__,threads=1,lock=LOCK,
                compiler=subprocess.getoutput('g++ --version').splitlines()[0]),working_directory=str(Path.cwd()),
            source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sha256={str(f):sha(f) for f in files}),
            config_paths=[str(CFG)],dataset=dict(name='E025 E004-order SPANN p35, E022 bills & time traces',sha256={}),
            notes='CPU only; not H200/HBF measurements. Infinite pending queue, no bank wait and faster GPU are explanatory diagnostics only.')
        write(record,info)
        with (out/'stdout.log').open('x') as log:
            try:
                for p in inputs+[CLOCK]:
                    m=p.parent.parent/'run.json';h=sha(p);j=json.loads(m.read_text())
                    assert j['status']=='completed' and j['raw_sha256'][str(p)]==h
                    info['dataset']['sha256'].update({str(p):h,str(m):sha(m)})
                write(record,info)
                rc=subprocess.run([sys.executable,'-B',str(E/'code/replay.py'),rid,'worker'],stdout=log,stderr=subprocess.STDOUT).returncode
            except Exception:traceback.print_exc(file=log);rc=1
        dig={str(p):sha(p) for p in sorted(out.iterdir())}
        info.update(status='completed' if rc==0 else 'failed',finished_at=stamp(),exit_code=rc,raw_paths=list(dig),raw_sha256=dig)
        write(record,info);print((out/'stdout.log').read_text()[-900:]);sys.exit(rc)
if __name__=='__main__':
    if sys.argv[2:]==['worker']:simulate(E/'results'/sys.argv[1]/'raw')
    else:launch(sys.argv[1])
