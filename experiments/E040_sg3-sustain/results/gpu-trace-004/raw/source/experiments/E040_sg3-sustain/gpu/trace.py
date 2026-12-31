"""Replay recorded EventLab snapshots, ACKs, copy completion and retirement on CUDA."""
import csv, hashlib, json, re, sys
from pathlib import Path
import numpy as np
import cupy as cp
from run import E, OLD, ROOT, sha, rel, nvidia

N=11559448
U=np.uint32
def digest(a):
    assert a.flags.c_contiguous
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()
def read(path):
    with path.open() as f:
        return [{k:(v if k=='stage' else int(v)) for k,v in row.items()} for row in csv.DictReader(f)]
def load(path):
    return json.loads(path.read_text())

def input_file(directory,path):
    m=load(directory/'run.json')
    assert m['status']=='completed' and sha(path)==m['raw_sha256'][rel(path)]
    return path

def source_image(plan):
    # The real E036 media image is page-major. The protected group consists
    # of pages 256 DLUs apart. Fetch these pages outside the causal replay.
    p=Path('/data/anns-hbf-e036/image-001/complete.json')
    img=load(p);path=Path(img['path'])
    assert img['bytes']==path.stat().st_size==38400000000
    matrix=np.memmap(path,'u1','r',shape=(9375000,4096))
    group_pages=np.empty((len(plan),2048,4096),'u1')
    index=np.full(65536,0xffffffff,'u4')
    inspect={}
    for ix,(epoch,key,target) in enumerate(plan):
        start=((key>>11)<<19)+(key&255)
        assert not (target&0x700) and (key&255)==(target&255)
        dst=(target>>11)*256+(target&255)
        assert index[dst]==0xffffffff
        index[dst]=ix
        group_pages[ix]=matrix[start:start+2048*256:256]
        inspect[str(key)]=dict(start=start,step=256,sha256=digest(group_pages[ix]))
    return group_pages,index,dict(manifest=sha(p),source_path=str(path),sha256=digest(group_pages),groups=inspect)

def parse_case(folder,plan,starts):
    listed=['receipt.json','moves.csv','stats.json','groups.csv','physical.u32','ack.u32',
           'snapshots.csv','launches.csv','bells.csv']
    hashes={rel(folder/name):sha(folder/name) for name in listed}
    assert load(folder/'receipt.json')['returncode']==0
    stats=load(folder/'stats.json')
    assert stats['drained'] and stats['maintenance']==folder.name[:-3] and stats['moves']==len(plan)
    assert stats['delivered']==stats['cq_retired']==N and stats['peak_qd']<=20000
    assert (folder/'ack.u32').stat().st_size==(folder/'physical.u32').stat().st_size==4*N
    events=[]
    for stage,name in [('snapshot','snapshots.csv'),('launch','launches.csv')]:
        table=read(folder/name)
        assert [r['epoch'] for r in table]==list(range(1,33))
        for r in table:events.append((r['ticks'],r['acks'],stage,r['epoch']-1))
    stages={s:{} for s in ['request','commit','erase','free']}
    for r in read(folder/'moves.csv'):
        stage=r['stage']
        if stage not in stages:continue
        ix=plan.index((r['epoch'],r['key'],r['target']))
        assert ix not in stages[stage]
        stages[stage][ix]=r
        if stage!='request':
            assert r['pages']==2048 and (stage=='commit' or r['refs']==0)
            events.append((3*r['ps'],r['acks'],stage,ix))
    assert all(len(entries)==len(plan) for entries in stages.values())
    spec=np.array([(*o,stages['commit'][ix]['refs']) for ix,o in enumerate(plan)],'u4')
    assert int(spec[:,3].sum())==stats['old_at_commit']
    events.sort(key=lambda e:(e[0],e[1],['commit','erase','free','snapshot','launch'].index(e[2])))
    ack=np.memmap(folder/'ack.u32','<u4','r')
    physical=np.memmap(folder/'physical.u32','<u4','r')
    assert int(ack.max())<N
    pos=np.empty(N,'u4');pos[ack]=np.arange(N,dtype='u4')
    assert np.array_equal(ack[pos],np.arange(N,dtype='u4'))
    cursor=published=retired=0
    for ticks,last,stage,ix in events:
        assert cursor<=last<=N and (last==cursor or int(ack[cursor:last].max())<published)
        if stage=='snapshot':
            assert published==starts[ix] and ix<retired+2
            published=starts[ix+1]
        elif stage=='launch':
            assert ix==retired and int(pos[starts[ix]:starts[ix+1]].max())<last
            retired+=1
        cursor=last
    assert cursor==published==N and retired==32
    return hashes,stats,events,spec,ack,physical

def run(out,rid,*cases):
    assert __debug__ and re.fullmatch('[a-z0-9-]+',rid) and cases and len(cases)==len(set(cases))
    planbase=E/'results/gpu-002'
    triggers=input_file(planbase,planbase/'raw/triggers.csv')
    plan_by_rep=[[(r['epoch'],r['key'],r['target']) for r in read(triggers) if r['rep']==rep] for rep in (0,1)]
    assert plan_by_rep[0]==plan_by_rep[1] and len(plan_by_rep[0])==10
    plan=plan_by_rep[0]
    source='\n'.join((ROOT/'src'/f).read_text() for f in ['gpu_ftl.hpp','gpu_maintenance.hpp','gpu_maintenance.cu','gpu_maintenance_trace.cu'])
    mod=cp.RawModule(code=source,options=('-std=c++17',))
    names='copy_fault copy_fault_state state_size reset submit publish charge allocate_targets audit real_copy verify_copy transition trace_ack'
    funcs={k:mod.get_function(k) for k in names.split()}
    for f in funcs.values():f.compile()
    def call(k,n,*args,threads=256):
        funcs[k](((int(n)+threads-1)//threads,),(threads,),args)
    size=cp.empty(1,'u4');call('state_size',1,size,threads=1)
    state=cp.empty(int(size.get()[0]),'u1')
    pages,index,media=source_image(plan)
    originals=cp.asarray(pages);targets=cp.empty_like(originals);indices=cp.asarray(index)
    print('Real media groups',media['sha256'],flush=True)
    issued=cp.empty((N,4),'u4');pins=cp.empty((N,2),'u4')
    bells=cp.empty((45163,2),'u4')
    seen=cp.empty(N,'u4');landed=cp.empty(N,'u4')
    totals=cp.empty(4,'u4');status=cp.empty(7,'u4');ops=cp.empty((1024,4),'u4')
    stream=cp.cuda.Stream(non_blocking=True)
    # Reject a torn write. One altered byte omits one completion bit,
    # prevents publication and preserves the original live mapping.
    state.fill(0);targets.fill(0);status.fill(0);totals.fill(0)
    call('reset',65536,state)
    first=cp.asarray([(*plan[0],0)],'u4')
    call('copy_fault',1,state,first,threads=1)
    call('real_copy',2048*256,state,first,U(0),originals,targets)
    targets[0,2032,100]^=np.uint8(1)
    call('verify_copy',2048*256,state,first,U(0),originals,targets)
    call('transition',1,state,first,U(0),U(0),totals,threads=1)
    call('copy_fault_state',1,state,first,totals,threads=1)
    fault=totals.get().tolist()
    assert fault==[2048,2047,0,1],fault
    reports=[]
    for case in cases:
        assert re.fullmatch('(batch8|slice8|slice1|auto8)-r[01]',case)
        rep=int(case[-1]);folder=E/'results'/rid/'raw'/case
        sq_path=OLD/f'gpu/stable-001/commands{rep}.bin'
        sq_sha=sha(sq_path)
        assert sq_sha==load(sq_path.parent/'summary.json')['outputs'][sq_path.name]
        sq=np.memmap(sq_path,'<u4','r').reshape(N,4)
        starts=np.r_[0,np.cumsum(np.bincount(sq[:,3],minlength=33)[1:])]
        assert len(starts)==33 and starts[-1]==N
        hashes,stats,events,spec,ack,physical=parse_case(folder,plan,starts)
        mapped=cp.asarray(sq);desc=cp.asarray(spec);ordinal=cp.asarray(ack)
        oracle=cp.asarray(physical);bounds=cp.asarray(starts.astype('u4'))
        for data in (state,seen,landed,totals,status,issued,bells):data.fill(0)
        targets.fill(0x5a)
        call('reset',65536,state);cp.cuda.Device().synchronize()
        cursor=published=bell=0
        with stream:
            stream.begin_capture()
            for tick,end,stage,ix in events:
                if end>cursor:
                    call('trace_ack',end-cursor,state,mapped,issued,pins,oracle,ordinal,bounds,seen,landed,
                         U(cursor),U(end-cursor),U(published),indices,originals,targets,totals)
                cursor=end
                if stage=='snapshot':
                    n=int(starts[ix+1]-starts[ix])
                    call('submit',n,state,mapped,issued,pins,U(published),U(n),U(ix+1),U(1))
                    call('publish',(n+255)//256,state,bells,U(bell),U(n),U(ix+1))
                    published+=n;bell+=(n+255)//256
                elif stage=='launch':
                    call('charge',36864,state,U(ix+1))
                    call('allocate_targets',32,state,U(ix+1),threads=32)
                else:
                    if stage=='commit':
                        for fun in ('real_copy','verify_copy'):
                            call(fun,2048*256,state,desc,U(ix),originals,targets)
                    call('transition',1,state,desc,U(ix),U(['commit','erase','free'].index(stage)),totals,threads=1)
            graph=stream.end_capture()
            graph.launch(stream)
        stream.synchronize()
        call('audit',65536,state,status,ops)
        observed=status.get().tolist();extra=totals.get().tolist()
        assert observed==[len(plan),len(plan),0,0,stats['remapped'],0,0],(case,observed,extra)
        assert extra==[stats['old_at_commit'],len(plan),len(plan),stats['remapped']],extra
        assert cursor==published==N and bell==len(bells)
        assert cp.min(seen).item()>0 and cp.min(landed).item()>0
        assert np.array_equal(ops[:len(plan),:3].get(),spec[:,:3])
        assert np.array_equal(bells.get(),np.array([(r['epoch'],r['count']) for r in read(folder/'bells.csv')],'u4'))
        assert digest(targets.get())==media['sha256']
        assert all(sha(ROOT/k)==v for k,v in hashes.items())
        free,total=cp.cuda.runtime.memGetInfo()
        assert total-free<=7*2**30
        record=dict(case=case,sq_sha256=sq_sha,inputs=hashes,events=events,launches=1,acks=cursor,
                    published=published,doorbells=bell,copies_bytes=pages.nbytes,relocated=observed[4],
                    relocated_checked_bytes=observed[4]*4096,commit_refs=extra[0],errors=observed[5],
                    refs_left=observed[6],committed=observed[1],erased=extra[1],reclaimed=extra[2],gpu_bytes=total-free)
        reports.append(record)
        print(case,'commands',published,'old refs at commit',extra[0],'relocated',observed[4],flush=True)
        del graph,mapped,desc,ordinal,oracle,bounds
    (out/'trace.json').write_text(json.dumps(dict(origin=rid,trigger_sha=sha(triggers),corrupt_byte_check=fault,media=media,cases=reports,
                                  cuda=cp.cuda.runtime.runtimeGetVersion(),cupy=cp.__version__,numpy=np.__version__),indent=2))
if __name__=='__main__':run(Path(sys.argv[1]),*sys.argv[2:])
