"""T075. Diagnose fixed route gates and a hindsight prefix lower bound on the E016 workload."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
from datetime import datetime,timezone
from contextlib import redirect_stdout,redirect_stderr
import csv,fcntl,hashlib,json,platform,shlex,shutil,subprocess,sys,time,traceback
import numpy as np
E=Path('experiments/E026_route-gate')
SOURCE=E/'code/oracle.py'
REF=E.parent/'E023_page-prune/verification'
OLD=E.parent/'E025_shared-page/results/ref-001/run.json'
LOCK='/tmp/anns-e026-oracle.lock'
LIMITS=[0,.1,.2,.3]
CFG=dict(task='T075',thresholds_squared_l2=LIMITS,head_prefix=[0,10],
    workload='E016 SPANN p35 frozen routes 2x1024, 64 per batch, E004 physical order',
    criterion='Preserve every final ID in retained lists or seed. A missing ID definitively changes the ordered result. No recall estimates for invalid modes.',
    rules='If threshold gate fires, read only active heads within the fixed prefix and retain all ten seed keys. If not, run p35.',
    oracle='Hindsight shortest head-rank prefix covering all frozen final IDs, accounting for repeated list owners. Not deployable.',
    metrics='Query count triggered and changed, removed active references, physical page unions by cohort within original batches. Heads are one-based, query indices zero-based.')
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
    src=np.load(REF/'oracle.npz')
    keys=src['final'];seed=src['seed'];scores=src['heads']
    assert np.array_equal(keys.astype('i4'),ref.frozen)
    assert np.array_equal(ref.unpack(seed),scores[:,:10])
    assert np.array_equal(ref.hits(keys).reshape(2,1024).sum(1),[9735,9735])
    assert np.array_equal(ref.db['heads'][ref.h[:,:10]],seed.astype('i4'))
    assert np.all(np.sort(seed.astype('i4'),axis=1)[:,1:]!=np.sort(seed.astype('i4'),axis=1)[:,:-1])
    assert np.all(np.sort(ref.frozen,axis=1)[:,1:]!=np.sort(ref.frozen,axis=1)[:,:-1])
    assert np.all(keys[:,1:]>keys[:,:-1]) and np.all(np.diff(scores,axis=1)>=0)
    n=np.diff(ref.off)[ref.h]*ref.on
    cap=scores[:,:1]*np.float32(1.8)
    assert np.array_equal(ref.on,((scores<=cap)|(cap<=.1))&(np.diff(ref.off)[ref.h]>0))
    tau=scores[:,9];zero=(tau==0)
    assert np.flatnonzero(zero).tolist()==[471,952,1495,1976]
    assert n.sum()==80870579
    # Freeze all online decisions before consulting any winner memberships.
    rules={'p35':(np.zeros(2048,bool),np.full(2048,35))}
    for x in LIMITS:
        for k in CFG['head_prefix']:
            use=tau<=np.float32(x)
            rules[f'tau{x:g}_top{k}']=(use,np.where(use,k,35))
    oracle=np.full(2048,35)
    rules['oracle_prefix']=(np.ones(2048,bool),oracle)
    names=list(rules)
    assert len(names)<=16
    bits=np.array([1<<j for j in range(len(rules))],'u2')
    page=ref.poses(ref.post,ref.off)[ref.post]>>2
    viable=np.unpackbits(src['seed_candidates'],count=int(n.sum()),bitorder='little')
    assert viable.sum()==5936790
    # Each query has ten distinct IDs. Track earliest active rank containing each.
    tag=np.full(ref.M,-1,'i1')
    first=np.full((2048,10),36,'i2')
    stats=np.zeros((32,len(rules),3),'i8')
    empty=np.zeros((2048,35),bool)
    qrows=[];offset=0
    slot=np.full(ref.M//4,-1,'i4')
    ranks=np.arange(1,36)
    for b in range(32):
        ids=ref.pages(ref.ix[b]);assert len(ids)>0 and np.all(np.diff(ids)>0)
        slot[ids]=np.arange(len(ids),dtype='i4')
        sink=np.zeros((2,len(ids)),'u2')
        for i in range(64*b,64*b+64):
            targets=ref.frozen[i]
            tag[targets]=np.arange(10)
            inseed=(seed[i,:,None].astype('i4')==targets[None,:])
            assert (seed[i,:,None][np.nonzero(inseed)[0],0]==keys[i,np.nonzero(inseed)[1]]).all()
            first[i,inseed.any(0)]=0
            groups=[]
            for j in np.flatnonzero(ref.on[i]):
                h=ref.h[i,j];lo,hi=ref.off[h:h+2]
                assert hi-lo==n[i,j]>0
                area=tag[ref.post[lo:hi]]
                u=np.flatnonzero(area>=0)
                wins=viable[offset:offset+len(area)]
                assert np.all(wins[u])
                if len(u):np.minimum.at(first[i],area[u],j+1)
                empty[i,j]=not np.any(wins)
                offset+=len(area)
                groups.append(page[lo:hi])
            assert np.all(first[i]<=35)
            tag[targets]=-1
            oracle[i]=first[i].max()
            if oracle[i]==0:assert np.array_equal(np.sort(seed[i]),keys[i])
            cut=np.array([z[1][i] for z in rules.values()])
            allowed=(cut[:,None]>=ranks[None,:])
            token=bits@allowed.astype('u2')
            idx=slot[np.concatenate(groups)]
            assert idx.min()>=0
            np.bitwise_or.at(sink[int(zero[i])],idx,np.repeat(token,n[i].astype('i8')))
            qrows.append(dict(q=i,pass_id=i//1024,cohort='zero' if zero[i] else 'ordinary',tau=float(tau[i]),
                active_lists=int(ref.on[i].sum()),lists_without_seed_contender=int(empty[i].sum()),records=int(n[i].sum()),
                oracle_prefix=int(oracle[i]),retained_lists=int((ref.on[i]&(ranks<=oracle[i])).sum()),retained_records=int(n[i,ranks<=oracle[i]].sum()),
                required_ranks=' '.join(map(str,first[i])),final_ids=' '.join(map(str,targets))))
        for c,mark in enumerate((sink[0],sink[1],sink[0]|sink[1])):
            for j,bit in enumerate(bits):stats[b,j,c]=np.count_nonzero(mark&bit)
        assert stats[b,0,2]==len(ids)
        slot[ids]=-1
        if b%8==7:print('replayed',b+1,'batches',flush=True)
    assert offset==len(viable)
    assert stats[:,0,:].sum(0).tolist()==[31079810,93464,31143678]
    assert np.array_equal((first.max(1)==0),np.all(np.sort(seed,axis=1)==keys,axis=1))
    examples=[];summary=[];pages=[]
    for j,(m,(trigger,cut)) in enumerate(rules.items()):
        miss=(first>cut[:,None]);changed=miss.any(1)
        if m in ('oracle_prefix','p35'):assert not changed.any()
        for c,cohort in enumerate(('ordinary','zero','all')):
            mask=[~zero,zero,np.ones_like(zero)][c]
            samples=np.flatnonzero(mask&changed)
            if len(samples) and c<2:
                i=int(samples[0]);k=int(np.argmax(first[i]))
                examples.append(dict(mode=m,cohort=cohort,q=i,tau=float(tau[i]),seed_ids=seed[i].astype('i4').tolist(),
                  ordered_ids=ref.frozen[i].tolist(),missing_id=int(ref.frozen[i,k]),first_rank=int(first[i,k]),
                  head_id=int(ref.h[i,first[i,k]-1]),head_squared_l2=float(scores[i,first[i,k]-1]),target_squared_l2=float(ref.unpack(keys)[i,k])))
            for b in range(32):
                pages.append(dict(mode=m,cohort=cohort,b=b,pages=int(stats[b,j,c]),saved=int(stats[b,0,c]-stats[b,j,c])))
            for rep in (0,1,2):
                ix=mask&(np.arange(2048)//1024==rep) if rep<2 else mask
                seg=slice(rep*16,rep*16+16) if rep<2 else slice(None)
                keep=(cut[ix,None]>=ranks[None,:])
                total=int(n[ix].sum());paid=int(n[ix][keep].sum())
                p=int(stats[seg,0,c].sum());live=int(stats[seg,j,c].sum())
                summary.append(dict(mode=m,cohort=cohort,pass_id=str(rep) if rep<2 else 'both',queries=int(ix.sum()),
                    triggered=int(trigger[ix].sum()),changed=int(changed[ix].sum()),missing_ids=int(miss[ix].sum()),
                    seed_exact=int((oracle[ix]==0).sum()),lists=int(ref.on[ix].sum()),empty_at_seed=int(empty[ix].sum()),
                    retained_lists=int((ref.on[ix]&keep).sum()),records=total,retained_records=paid,
                    saved_records_pct=100*(total-paid)/total,pages=p,retained_pages=live,saved_pages_pct=100*(p-live)/p))
            if c==2:print(summary[-1],flush=True)
    table(out/'queries.csv',qrows);table(out/'summary.csv',summary);table(out/'pages.csv',pages)
    archive(out/'examples.json',examples)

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
