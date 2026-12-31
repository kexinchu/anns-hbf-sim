"""Check real FP16 answers and measure concurrent return writes on the local GPU.
CPU reads the immutable media fixture outside all device timings. No timing from
these reads or from the checking loop enters simulated service time.
"""
import csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import cupy as cp
from record import ROOT,E,sha

F=ROOT/'experiments/E038_anns-sg3-replay'
OLD=Path(json.loads((F/'input/contract.json').read_text())['source_tree'])
G=524288
I=np.int32
def data(rel):
    p=OLD/'experiments/E036_locality-service/results'/rel
    run=json.loads((p.parent.parent/'run.json').read_text())
    assert run['status']=='completed' and run['raw_sha256'][str(p.relative_to(OLD))]==sha(p)
    return p
def clock(fn,s):
    start,stop=cp.cuda.Event(),cp.cuda.Event()
    t=time.perf_counter_ns();start.record(s);fn();stop.record(s);stop.synchronize()
    return cp.cuda.get_elapsed_time(start,stop),(time.perf_counter_ns()-t)/1e6

def main(out,cmdpath):
    assert __debug__
    paths=[data(p) for p in ['design-layout-001/raw/rows.i32','design-layout-001/raw/ranges.npz',
           'host-routegemm-002/raw/ranks.npz','host-rangescore-001/raw/answers.npz']]
    paths += [ROOT/'build/laion-ivf/graph-v1/query.npy',ROOT/'build/laion-ivf/scale/data/30m.gt.npy',
              Path('/data/anns-hbf-e036/image-001/complete.json'),F/'results/input-001/raw/batches.json']
    layout,ranks,answers=map(np.load,paths[1:4])
    queries=np.load(paths[4])[:1024];truth=np.load(paths[5])[256:1280]
    img=json.loads(paths[6].read_text());batches=json.loads(paths[7].read_text())
    assert img['rows_sha256']==sha(paths[0]) and img['ranges_sha256']==sha(paths[1])
    assert Path(img['path']).stat().st_size==img['bytes']
    fd=os.open(img['path'],os.O_RDONLY)
    paths+=[cmdpath/f'commands{rep}.bin' for rep in range(2)]
    (out/'inputs.json').write_text(json.dumps({str(f):sha(f) for f in paths},indent=2))
    mod=cp.RawModule(code=(E/'code/score.cu').read_text(),options=('-std=c++17',))
    flags,owners,score,push=[mod.get_function(n) for n in ('flags','owners','linear_guard','push')]
    for fn in flags,owners,score,push:fn.compile()
    stream=cp.cuda.Stream.null;rx=cp.cuda.Stream(non_blocking=True)
    peak=0
    def memory():
        nonlocal peak
        free,total=cp.cuda.runtime.memGetInfo()
        peak=max(peak,total-free)
        assert peak<=7*2**30,(peak,'GPU cap')
    heads=np.full(9375000,-1,'i4')
    for h,(st,size) in enumerate(zip(layout['start_slot'].ravel(),layout['count'].ravel())):
        heads[st//4:st//4+(size+3)//4]=h
    rows=cp.asarray(np.fromfile(paths[0],'<i4'));dh=cp.asarray(heads)
    # Two actual 2 GiB slots plus route/index scratch reserved while scoring.
    slots=cp.empty((2,G*4,512),'f2')
    scratch=cp.empty(1800*2**20,'u1');scratch.fill(0)
    sys.path.insert(0,str(E/'gpu'))
    from device import Front
    stable=cmdpath.name.startswith('stable-')
    front=Front(cp,E/('gpu/device-001/production.npz' if stable else 'gpu/reference-001/inputs.npz'),external_slots=True)
    marks=cp.zeros(4,'u8')
    init=cp.asarray(np.array([2**64-1,0,2**64-1,0],dtype='u8'))
    ids=cp.empty(G*4,'u4');own=cp.empty(G*4,'u8')
    mask=cp.empty(223454,'u8');top=cp.empty((64,10),'u8')
    host=cp.cuda.alloc_pinned_memory(64*10*8)
    returned=np.frombuffer(host,'u8',count=640).reshape(64,10)
    # Same query in the two repetitions. Reuse immutable payload only if
    # the destination-indexed page vectors are identical.
    cmds=[np.memmap(f,'<u4','r').reshape(-1,4) for f in paths[-2:]]
    logs=[];checks=[];answers_out={};offset=0
    for k in range(16):
        sl=slice(k*64,(k+1)*64)
        q=cp.asarray(queries[sl]);qh=q.astype('f2')
        inputs=[cp.asarray(ranks[f'p{r}'][sl]) for r in range(2)]
        states=[cp.asarray(ranks[f'p{r}_seed'][sl]) for r in range(2)]
        assert batches[k]['pages']==batches[k+16]['pages']
        for j,n in enumerate((G,batches[k]['pages']-G)):
            payload=np.empty((n,4096),'u1')
            for rep in range(2):
                b=16*rep+k;cmd=cmds[rep][offset:offset+n]
                assert (cmd[:,3]==2*k+j+1).all() and (cmd[:,0]%64==0).all() and (cmd[:,2]>>4==4).all()
                dest=cmd[:,1]-j*G
                assert np.array_equal(np.sort(dest),np.arange(n))
                pp=np.empty(n,'i4');pp[dest]=(cmd[:,0]//64)*16+(cmd[:,2]&15)
                assert pp.min()>=0 and pp.max()<len(heads) and heads[pp].min()>=0
                if not rep:
                    pages=pp
                    cuts=np.r_[0,np.flatnonzero(np.diff(pp)!=1)+1,n]
                    for a,z in zip(cuts,cuts[1:]):
                        v=memoryview(payload[a:z]).cast('B')
                        if os.preadv(fd,[v],int(pp[a])*4096)!=len(v):raise IOError('short media read')
                    slots[j,:4*n].view('u1').reshape(n,4096).set(payload)
                else:np.testing.assert_array_equal(pp,pages)
                front.plan(b,frozen=not stable)
                front.publish(j,2*k+j+1)
                dc=front.sq[j]
                np.testing.assert_array_equal(dc[:n].get(),cmd)
                assert int(front.err.get()[0])==0 and int(front.header[j].get()[0])==n
                mask.fill(0)
                flags((64,),(128,),(inputs[rep],mask))
                np.testing.assert_array_equal(mask.get(),front.owner.get())
                owners(((n+255)//256,),(256,),(dc,dh,rows,mask,I(n),ids,own))
                assert int(cp.count_nonzero(own[:4*n]))==int(cp.count_nonzero(ids[:4*n]!=0xffffffff))
                def do_score():score(((4*n+7)//8,),(256,),(own,ids,slots[j],q,qh,I(0),I(n*4),top,marks))
                top[:]=states[rep];do_score();stream.synchronize()
                ref=top.get()
                for t in range(3):
                    for busy in ([0,1] if (t+rep+j)%2==0 else [1,0]):
                        top[:]=states[rep];marks[:]=init;stream.synchronize()
                        w0,w1=cp.cuda.Event(),cp.cuda.Event()
                        if busy:
                            w0.record(rx)
                            push((24,),(256,),(slots[1-j],I(G*4096//16),I(b),marks),stream=rx)
                            w1.record(rx)
                        ms,wall=clock(do_score,stream)
                        if busy:w1.synchronize()
                        np.testing.assert_array_equal(ref,top.get())
                        a,z,c,d=map(int,marks.get())
                        assert z>a and (not busy or d>c)
                        overlap=max(0,min(z,d)-max(a,c)) if busy else 0
                        logs.append(dict(score_begin_ns=a,score_end_ns=z,rx_begin_ns=c if busy else 0,rx_end_ns=d,
                                         concurrent_ns=overlap,rep=rep,batch=k,group=j,trial=t,busy=busy,pages=n,cuda_ms=ms,
                                         wall_ms=wall,write_ms=cp.cuda.get_elapsed_time(w0,w1) if busy else 0,
                                         write_bytes=G*4096*busy))
                states[rep][:]=top
                if j:
                    for t in range(4):
                        event,wall=clock(lambda:top.get(out=returned,stream=stream,blocking=False),stream)
                        if t:checks.append(dict(rep=rep,batch=k,trial=t-1,cuda_ms=event,wall_ms=wall,bytes=returned.nbytes))
                    np.testing.assert_array_equal(returned,answers[f'plain{b:02}'])
                    assert hashlib.sha256(returned).hexdigest()==batches[b]['answer_sha']
                    hits=int((returned.astype('u4')[:,:,None]==truth[sl,None,:]).any(2).sum())
                    assert hits==batches[b]['hits']
                    answers_out[f'keys{b:02}']=returned.copy()
                memory()
            offset+=n
            del payload
        print(k,offset,peak,flush=True)
    assert offset==11559448 and len(answers_out)==32
    os.close(fd)
    for path,info in [('scores.csv',logs),('return.csv',checks)]:
        with (out/path).open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(info[0]));w.writeheader();w.writerows(info)
    np.savez_compressed(out/'keys.npz',**answers_out)
    (out/'stats.json').write_text(json.dumps(dict(peak_bytes=peak,slot_bytes=slots.nbytes,scratch_bytes=scratch.nbytes,
        front_bytes=sum(front.memory.values()),checked_keys=20480,hits=[sum(a['hits'] for a in batches[i:i+16]) for i in (0,16)],cupy=cp.__version__),indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
