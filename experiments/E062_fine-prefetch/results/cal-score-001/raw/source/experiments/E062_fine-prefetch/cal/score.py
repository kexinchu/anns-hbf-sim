"""Check E039 real FP16 scores at each cut. Paired free timings, common payload, distinct partition and Top-10 states."""
import csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import cupy as cp
from record import ROOT,E,sha
from common import G as GROOT, BIG, plans, FIXED,pinned
G=524288;I=np.int32
F=ROOT/'experiments/E038_anns-sg3-replay'
OLD=Path(json.loads((F/'input/contract.json').read_text())['source_tree'])
def artifact(rel):
    p=OLD/'experiments/E036_locality-service/results'/rel
    run=json.loads((p.parent.parent/'run.json').read_text())
    assert run['status']=='completed' and run['raw_sha256'][str(p.relative_to(OLD))]==sha(p)
    return p

def main(out,cuts):
    assert __debug__
    paths=[artifact(p) for p in ['design-layout-001/raw/rows.i32','design-layout-001/raw/ranges.npz',
           'host-routegemm-002/raw/ranks.npz','host-rangescore-001/raw/answers.npz']]
    paths += [ROOT/'build/laion-ivf/graph-v1/query.npy',ROOT/'build/laion-ivf/scale/data/30m.gt.npy',
              Path('/data/anns-hbf-e036/image-001/complete.json'),F/'results/input-001/raw/batches.json']
    ref=json.loads((GROOT/'results/score-004/raw/inputs.json').read_text())
    for p in paths:assert ref[str(p)]==sha(p)
    layout,ranks,answers=map(np.load,paths[1:4])
    queries=np.load(paths[4])[:1024];truth=np.load(paths[5])[256:1280]
    img=json.loads(paths[6].read_text());batches=json.loads(paths[7].read_text())
    assert img['rows_sha256']==sha(paths[0]) and img['ranges_sha256']==sha(paths[1])
    assert Path(img['path']).stat().st_size==img['bytes']
    fd=os.open(img['path'],os.O_RDONLY)
    src=Path('/data/anns-hbf-e039-order/order-gpu-001/commands0.bin')
    signed=json.loads((GROOT/'results/order-gpu-001/raw/checks.json').read_text())['outputs']
    assert len(set(signed.values()))==1 and signed[str(src)]==sha(src)
    cmd=np.memmap(src,mode='r',dtype='<u4').reshape(-1,4)
    kernel=GROOT/'code/score.cu'
    oldsrc=GROOT/'results/score-004/raw/source'/kernel.relative_to(ROOT)
    assert sha(oldsrc)==json.loads((GROOT/'results/score-004/run.json').read_text())['raw_sha256'][str(oldsrc.relative_to(ROOT))]
    kernel=oldsrc
    paths.extend([src,kernel,GROOT/'gpu/device-001/production.npz'])
    (out/'inputs.json').write_text(json.dumps({str(f):sha(f) for f in paths},indent=2))
    source=kernel.read_text().replace('dst=c.y%524288;', 'dst=i;')
    assert source!=kernel.read_text()
    (out/'profile.cu').write_text(source)
    mod=cp.RawModule(code=source,options=('-std=c++17',))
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
    slots=cp.empty((2*G*4,512),'f2')
    scratch=cp.empty(1800*2**20,'u1');scratch.fill(0)
    signed=json.loads(pinned(E/'results/cal-gpu-001','checks.json').read_text())['sq']
    cmds={}; plan={k:plans(k) for k in cuts}
    sq=cp.empty((G,4),'u4')
    for n in cuts:
        for rep in range(2):
            path=BIG/'cal-gpu-001'/f'k{n}'/f'commands{rep}.bin'
            assert signed[str(path)]==sha(path)
            cmds[n,rep]=np.memmap(path,mode='r',dtype='<u4').reshape(-1,4)
    marks=cp.zeros(4,'u8')
    init=cp.asarray(np.array([2**64-1,0,2**64-1,0],dtype='u8'))
    ids=cp.empty(G*4,'u4');own=cp.empty(G*4,'u8')
    mask=cp.empty(223454,'u8');top=cp.empty((64,10),'u8')
    logs=[];checks=[];keys={};offset=0
    e0,e1,w0,w1=[cp.cuda.Event() for _ in range(4)]
    memory()
    for k in range(16):
        sl=slice(k*64,(k+1)*64)
        q=cp.asarray(queries[sl]);qh=q.astype('f2')
        size=batches[k]['pages']
        assert size==batches[k+16]['pages']
        original=cmd[offset:offset+size]
        pages=(original[:,0]//64)*16+(original[:,2]&15)
        assert np.array_equal(original[:,1],np.arange(size))
        payload=np.empty((size,4096),'u1')
        spans=np.r_[0,np.flatnonzero(np.diff(pages)!=1)+1,size]
        for a,z in zip(spans,spans[1:]):
            v=memoryview(payload[a:z]).cast('B')
            if os.preadv(fd,[v],int(pages[a])*4096)!=len(v):raise IOError('short media read')
        for rep in range(2):
            b=k+rep*16
            rank=cp.asarray(ranks[f'p{rep}'][sl])
            mask.fill(0);flags((64,),(128,),(rank,mask))
            order=cuts[k%len(cuts):]+cuts[:k%len(cuts)]
            if rep:order=order[::-1]
            for pos,cut in enumerate(order):
                state=cp.asarray(ranks[f'p{rep}_seed'][sl])
                for g in [u for u in plan[cut] if u['batch']==k]:
                    j=g['group'];a=g['within'];n=g['pages'];z=a+n
                    dst=g['dest'];epoch=g['epoch']
                    actual=cmds[cut,rep][offset+a:offset+z]
                    assert (actual[:,3]==epoch).all() and np.array_equal(actual[:,1],np.arange(n)+dst)
                    np.testing.assert_array_equal(actual[:,[0,2]],original[a:z][:,[0,2]])
                    dc=sq[:n];dc.set(actual)
                    data=slots[dst*4:(dst+n)*4];data.view('u1').reshape(n,4096).set(payload[a:z])
                    def score_group():
                        owners(((n+255)//256,),(256,),(dc,dh,rows,mask,I(n),ids,own))
                        score(((4*n+7)//8,),(256,),(own,ids,data,q,qh,I(0),I(n*4),top,marks))
                    top[:]=state;score_group();stream.synchronize()
                    expected=top.get()
                    assert int(cp.count_nonzero(own[:4*n]))==int(cp.count_nonzero(ids[:4*n]!=0xffffffff))
                    for t in range(3):
                        top[:]=state;marks[:]=init;stream.synchronize()
                        e0.record(stream);score_group();e1.record(stream);e1.synchronize()
                        np.testing.assert_array_equal(expected,top.get())
                        l,h,_,_=map(int,marks.get())
                        assert h>l
                        logs.append(dict(slots=cut,rep=rep,batch=k,position=pos,group=j,epoch=epoch,
                            trial=t,pages=n,cuda_ms=cp.cuda.get_elapsed_time(e0,e1),score_ns=h-l))
                    state[:]=top
                    memory()
                result=state.get()
                np.testing.assert_array_equal(result,answers[f'plain{b:02}'])
                assert hashlib.sha256(result).hexdigest()==batches[b]['answer_sha']
                hits=int((result.astype('u4')[:,:,None]==truth[sl,None,:]).any(2).sum())
                assert hits==batches[b]['hits']
                keys[f'c{cut}_keys{b:02}']=result
                checks.append(dict(slots=cut,rep=rep,batch=k,hits=hits,sha=batches[b]['answer_sha']))
        offset+=size
        del payload,v
        print('batch, total pages, peak VRAM',k,offset,peak,flush=True)
    os.close(fd)
    assert offset==len(cmd)==11_559_448 and len(keys)==len(cuts)*32
    for name,data in [('scores.csv',logs),('checks.csv',checks)]:
        with (out/name).open('x') as fp:
            writer=csv.DictWriter(fp,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
    np.savez_compressed(out/'keys.npz',**keys)
    (out/'stats.json').write_text(json.dumps(dict(peak_bytes=peak,slot_bytes=slots.nbytes,scratch_bytes=scratch.nbytes,
        checked_keys=20480*len(cuts),cuts=cuts,hits=[sum(a['hits'] for a in batches[i:i+16]) for i in (0,16)],cupy=cp.__version__),indent=2))
if __name__=='__main__': main(Path(sys.argv[1]),FIXED)
