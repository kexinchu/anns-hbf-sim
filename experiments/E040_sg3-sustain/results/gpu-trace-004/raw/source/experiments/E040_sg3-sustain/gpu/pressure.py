"""One real scoring group, with a separate resident metadata stream."""
import csv, hashlib, json, os, statistics, sys, time
from pathlib import Path
import numpy as np
import cupy as cp
from run import OLD, ROOT, sha, rel, nvidia
from bench import fixture, write, U, G

I=np.int32
REPEAT=16

def main(out):
    if not __debug__:raise RuntimeError('enable assertions')
    sys.path.insert(0,str(OLD/'gpu'))
    from device import Front
    plan=json.loads((ROOT/'experiments/E038_anns-sg3-replay/input/contract.json').read_text())
    before=Path(plan['source_tree'])
    def data(name):
        path=before/'experiments/E036_locality-service/results'/name
        run=json.loads((path.parent.parent/'run.json').read_text())
        assert run['status']=='completed' and sha(path)==run['raw_sha256'][str(path.relative_to(before))]
        return path
    paths=[data(f) for f in ['design-layout-001/raw/rows.i32','design-layout-001/raw/ranges.npz','host-routegemm-002/raw/ranks.npz']]
    paths.extend([ROOT/'build/laion-ivf/graph-v1/query.npy',Path('/data/anns-hbf-e036/image-001/complete.json'),OLD/'gpu/device-001/production.npz'])
    img=json.loads(paths[4].read_text());assert sha(paths[0])==img['rows_sha256'] and sha(paths[1])==img['ranges_sha256']
    sq,cq,starts,cuts,_,_,digests=fixture(0)
    layout=np.load(paths[1]);ranks=np.load(paths[2])
    first=sq[starts[1]:starts[2]];n=len(first)
    assert n==172491 and np.all(first[:,3]==2)
    heads=np.full(9375000,-1,'i4')
    for h,(st,sz) in enumerate(zip(layout['start_slot'].ravel(),layout['count'].ravel())):
        heads[st//4:st//4+(sz+3)//4]=h
    pages=np.empty(n,'u4')
    pages[first[:,1]-G]=(first[:,0]//64)*16+(first[:,2]&15)
    assert (heads[pages]>=0).all()
    payload=np.empty((n,4096),'u1')
    split=np.r_[0,np.flatnonzero(np.diff(pages)!=1)+1,n]
    with open(img['path'],'rb') as f:
        for a,z in zip(split[:-1],split[1:]):
            view=memoryview(payload[a:z]).cast('B')
            assert os.preadv(f.fileno(),[view],int(pages[a])*4096)==len(view)
    score_mod=cp.RawModule(code=(OLD/'code/score.cu').read_text(),options=('-std=c++17',))
    flags,owners,linear=[score_mod.get_function(name) for name in ('flags','owners','linear_guard')]
    for fun in flags,owners,linear:fun.compile()
    front=Front(cp,paths[5],external_slots=True)
    front.plan(0,frozen=False);front.publish(1,2)
    np.testing.assert_array_equal(front.sq[1][:n].get(),first)
    rows=cp.asarray(np.fromfile(paths[0],'<i4'));dh=cp.asarray(heads)
    slots=cp.empty((2,G*4,512),'f2');slots.fill(0)
    slots[1,:4*n].view('u1').reshape(n,4096).set(payload)
    reserve=cp.empty(1800*2**20,'u1');reserve.fill(0)
    own=cp.empty(G*4,'u8');ids=cp.empty(G*4,'u4')
    rank=cp.asarray(ranks['p0'][:64]);mask=cp.zeros(223454,'u8')
    flags((64,),(128,),(rank,mask))
    np.testing.assert_array_equal(mask.get(),front.owner.get())
    owners(((n+255)//256,),(256,),(front.sq[1],dh,rows,mask,I(n),ids,own))
    query=cp.asarray(np.load(paths[3])[:64]);qh=query.astype('f2')
    init=cp.asarray(ranks['p0_seed'][:64]);top=cp.empty_like(init)
    assert top.shape==(64,10)
    score_marks=cp.empty(4,'u8')
    score_init=cp.asarray([2**64-1,0,2**64-1,0],'u8')
    score=cp.cuda.Stream(non_blocking=True);producer=cp.cuda.Stream(non_blocking=True)
    source='\n'.join((ROOT/'src'/f).read_text() for f in ['gpu_ftl.hpp','gpu_maintenance.hpp','gpu_maintenance.cu'])
    mod=cp.RawModule(code=source,options=('-std=c++17',))
    names='state_size reset stamp submit publish confirm charge allocate_targets page_fixture notify_fixture audit'
    funcs={k:mod.get_function(k) for k in names.split()}
    for f in funcs.values():f.compile()
    def call(k,n,*args,threads=256):
        funcs[k](((int(n)+threads-1)//threads,),(threads,),args)
    size=cp.empty(1,'u4');call('state_size',1,size,threads=1)
    state=cp.empty(int(size.get()[0]),'u1')
    a,b,z=map(int,starts[2:5]);m=z-a;mid=int(cuts[3])-a
    assert cuts[2]==a and cuts[4]==z
    cmd=sq[a:z].copy();cmd[:,3]-=2
    resp=cq[a:z].copy();resp[:,0]-=a;resp[:,2]-=2
    src=cp.asarray(cmd);sink=cp.empty_like(src);answer=cp.asarray(resp)
    pins=cp.empty((m,2),'u4');seen=cp.empty(m,'u4');landed=cp.empty(m,'u4')
    bells=cp.empty((4096,2),'u4')
    bounds=cp.asarray([0,b-a]+[m]*31,'u4')
    markers=cp.empty((REPEAT,2),'u8');audit=cp.empty((REPEAT,7),'u4');ops=cp.empty((1024,4),'u4')
    cp.cuda.Device().synchronize()
    with producer:
        producer.begin_capture()
        for j in range(REPEAT):
            state.fill(0);seen.fill(0);landed.fill(0);call('reset',65536,state)
            call('stamp',1,markers,U(2*j),threads=1)
            for i,off,length in [(1,0,b-a),(2,b-a,z-b)]:
                call('submit',length,state,src,sink,pins,U(off),U(length),U(i),U(1))
                call('publish',(length+255)//256,state,bells,U(off//256),U(length),U(i))
            for i,off,length in [(1,0,mid),(2,mid,m-mid)]:
                call('confirm',length,state,src,answer,pins,bounds,seen,landed,U(off),U(length),U(0),U(1))
                call('charge',36864,state,U(i))
                call('allocate_targets',32,state,U(i),threads=32)
            call('page_fixture',2048,state)
            call('notify_fixture',1,state,threads=1)
            call('stamp',1,markers,U(2*j+1),threads=1)
            call('audit',65536,state,audit[j],ops)
        graph=producer.end_capture()
    labels=['score','queue','score_first','queue_first'];samples=[];peaks=[]
    keys_ref=None
    for trial in range(-1,6):
        for mode in labels[trial:]+labels[:trial]:
            use_score=mode!='queue';use_queue=mode!='score'
            top[:]=init;score_marks[:]=score_init;markers.fill(0);audit.fill(0)
            cp.cuda.Device().synchronize()
            f,t=cp.cuda.runtime.memGetInfo();peaks.append(t-f);assert t-f<=7*2**30
            sa,sb,qa,qb=(cp.cuda.Event() for _ in range(4))
            def do_score():
                sa.record(score)
                linear(((4*n+7)//8,),(256,),(own,ids,slots[1],query,qh,I(0),I(4*n),top,score_marks),stream=score)
                sb.record(score)
            def do_queue():
                qa.record(producer);graph.launch(producer);qb.record(producer)
            host=time.perf_counter_ns()
            if mode=='queue_first':do_queue()
            if use_score:do_score()
            if use_queue and mode!='queue_first':do_queue()
            cp.cuda.Device().synchronize()
            elapsed=time.perf_counter_ns()-host
            begin,finish=map(int,score_marks.get()[:2]) if use_score else (0,0)
            qmarks=markers.get()
            if use_score:
                assert finish>begin
                keys=top.get()
                if keys_ref is None:keys_ref=keys
                np.testing.assert_array_equal(keys_ref,keys)
            if use_queue:
                assert np.all(qmarks[:,1]>qmarks[:,0]) and not audit.get()[:,2:].any()
            overlap=sum(max(0,min(finish,int(y))-max(begin,int(x))) for x,y in qmarks)
            row=dict(mode=mode,trial=trial,score_ns=cp.cuda.get_elapsed_time(sa,sb)*1e6 if use_score else 0,
                 queue_ns=cp.cuda.get_elapsed_time(qa,qb)*1e6 if use_queue else 0,host_ns=elapsed,
                 score_begin=begin,score_end=finish,overlap_ns=overlap,queue_marks=json.dumps(qmarks.tolist()))
            samples.append(row)
    write(out/'pressure.csv',samples)
    np.save(out/'group-keys.npy',keys_ref)
    summary={}
    for mode in labels:
        rows0=[r for r in samples if r['mode']==mode and r['trial']>=0]
        summary[mode]={}
        for key in ('score_ns','queue_ns','host_ns','overlap_ns'):
            vals=[r[key] for r in rows0]
            summary[mode][key]=dict(mean=statistics.mean(vals),stdev=statistics.stdev(vals),
                    median=statistics.median(vals),low=min(vals),high=max(vals))
    data=dict(modes=summary,score_pages=n,score_batch=0,score_group=1,queue_pages=m,queue_batch=1,repeats=REPEAT,
              peak_bytes=max(peaks),reserved=reserve.nbytes,slots=slots.nbytes,keys=sha(out/'group-keys.npy'),
              payload_sha=hashlib.sha256(memoryview(payload).cast('B')).hexdigest(),inputs={str(p):sha(p) for p in paths},
              captured=digests,cuda=cp.cuda.runtime.runtimeGetVersion(),cupy=cp.__version__,numpy=np.__version__)
    (out/'summary.json').write_text(json.dumps(data,indent=2))
    print('peak',max(peaks),'overlap',(min(r['overlap_ns'] for r in samples if 'first' in r['mode'] and r['trial']>=0)))
if __name__=='__main__':main(Path(sys.argv[1]))
