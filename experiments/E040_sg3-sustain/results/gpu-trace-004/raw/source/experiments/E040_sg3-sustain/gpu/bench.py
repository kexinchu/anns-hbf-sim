"""Device measurements with captured real SQ and ACK. No CPU in the timed loop."""
import ctypes, csv, json, statistics, sys, time
from pathlib import Path
import numpy as np
import cupy as cp
from run import A, OLD, ROOT, rel, sha, nvidia

N,G=11559448,524288
U=np.uint32
TRIALS=5

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def write(path,data):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,data[0].keys());w.writeheader();w.writerows(data)

def fixture(rep):
    d=OLD/'results/stable-001'
    r=d/f'raw/plane-2-r{rep}'
    meta=json.loads((d/'run.json').read_text());assert meta['status']=='completed'
    b=OLD/'gpu/stable-001'
    p=b/f'commands{rep}.bin'
    manifest=json.loads((b/'summary.json').read_text())
    assert manifest['status']=='completed' and sha(p)==manifest['outputs'][p.name]==meta['raw_sha256'][rel(d/'raw/input'/p.name)]
    files={rel(p):sha(p)}
    for f in ('groups.csv','ack.u32','bells.csv','stats.json'):
        value=sha(r/f);assert value==meta['raw_sha256'][rel(r/f)];files[rel(r/f)]=value
    sq=np.memmap(p,'<u4','r').reshape(N,4)
    ack=np.memmap(r/'ack.u32','<u4','r',shape=N)
    starts=np.cumsum([0]+[int(x['pages']) for x in rows(r/'groups.csv')])
    assert len(starts)==33 and starts[-1]==N
    position=np.empty(N,'u4')
    position[ack]=np.arange(N,dtype='u4')
    assert np.array_equal(ack[position],np.arange(N,dtype='u4'))
    cuts=[0];bells=[];offsets=[0]
    for e,(lo,hi) in enumerate(zip(starts[:-1],starts[1:],strict=True),1):
        cuts.append(int(position[lo:hi].max())+1)
        assert cuts[-1]>cuts[-2] and (e%2 or cuts[-1]==hi)
        bells.extend((e,min(256,int(hi-i)),i) for i in range(lo,hi,256))
        offsets.append(len(bells))
    assert [(int(x['epoch']),int(x['count']),int(x['first_ordinal'])) for x in rows(r/'bells.csv')]==bells
    cq=np.empty((N,4),'u4')
    cq[:,0]=ack;cq[:,1]=sq[ack,1];cq[:,2]=sq[ack,3];cq[:,3]=0
    return sq,cq,starts,cuts,np.array(bells,'u4')[:,:2],offsets,files

def mapped(shape):
    nbytes=4*int(np.prod(shape))
    host=cp.cuda.alloc_pinned_memory(nbytes)
    arr=np.frombuffer(host,'u4',count=nbytes//4).reshape(shape)
    ptr=ctypes.c_void_p()
    err=ctypes.CDLL('libcuda.so.1').cuMemHostGetDevicePointer_v2(ctypes.byref(ptr),ctypes.c_void_p(host.ptr),0)
    assert err==0 and ptr.value
    storage=cp.cuda.UnownedMemory(ptr.value,nbytes,host,device_id=0)
    return arr,cp.ndarray(shape,'u4',memptr=cp.cuda.MemoryPointer(storage,0))

def expected(sq,starts,ops):
    ref=np.array(sq)
    updates=[]
    count=0
    for epoch,(a,b) in enumerate(zip(starts[:-1],starts[1:],strict=True),1):
        cmd=sq[a:b]
        p=(cmd[:,0]>>6)*16+(cmd[:,2]&15)
        group=(p>>19)*256+(p&255)
        for e,k,target,token in ops:
            if epoch<=e+(e%2):continue
            mask=group==((k>>11)*256+(k&255))
            if mask.any():
                physical=(p[mask]&0x7ffff)|((target>>8)<<16)
                ref[a:b,0][mask]=(physical>>4)*64
                count+=int(mask.sum())
    return ref,count

def run(out):
    source='\n'.join((ROOT/'src'/f).read_text() for f in ['gpu_ftl.hpp','gpu_maintenance.hpp','gpu_maintenance.cu'])
    mod=cp.RawModule(code=source,options=('-std=c++17',))
    names='sample state_size reset stamp submit publish confirm charge allocate_targets notify_fixture page_fixture audit faults write_pages'
    funcs={k:mod.get_function(k) for k in names.split()}
    for f in funcs.values():f.compile()
    def call(k,n,*args,threads=256):
        funcs[k](((int(n)+threads-1)//threads,),(threads,),args)
    size=cp.empty(1,'u4');call('state_size',1,size,threads=1)
    state=cp.zeros(int(size.get()[0]),'u1')
    call('reset',65536,state)
    passed=cp.zeros(3,'u4');call('faults',1,state,passed,threads=1)
    tests=passed.get().tolist();print('GPU fault test',tests,flush=True)
    assert tests[0]>2048 and tests[1:]==[0,1]
    # A malformed command fails closed even after its CUDA graph was captured.
    # Replayed completion must not decrement a second physical reference.
    tests_extra={}
    for case in ('bad_sq','duplicate','bad_status','out_of_window','bad_epoch'):
        state.fill(0);call('reset',65536,state)
        cmd=cp.asarray([[128,0,74,1],[128,1,75,1]],'u4')
        output=cp.zeros_like(cmd);local=cp.zeros((2,2),'u4');door=cp.zeros(2,'u4')
        flags=cp.zeros(3,'u4');seen2=cp.zeros(2,'u4');land2=cp.zeros(2,'u4')
        start=cp.asarray([0]+[2]*32,'u4')
        if case=='bad_sq':cmd[1,2]=0
        call('submit',2,state,cmd,output,local,U(0),U(2),U(1),U(1))
        call('publish',1,state,door,U(0),U(2),U(1))
        if case=='bad_sq':
            assert door.get().tolist()==[0,0]
        else:
            assert door.get().tolist()==[1,2]
            cq=cp.asarray([[0,0,1,0],[1,1,1,0]],'u4')
            if case=='duplicate':cq[1]=cq[0]
            elif case=='bad_status':cq[1,3]=1
            elif case=='out_of_window':cq[1,0]=20001
            else:cq[1,2]=2
            call('confirm',2,state,cmd,cq,local,start,seen2,land2,U(0),U(2),U(0),U(1))
        call('sample',1,state,flags,threads=1)
        fault=flags.get().tolist()
        expect={'bad_sq':1,'duplicate':16,'bad_status':8,'out_of_window':4,'bad_epoch':8}[case]
        assert fault==[expect,1,0] if case=='bad_sq' else fault==[expect,0,1],(case,fault)
        tests_extra[case]=dict(error=fault[0],refs_by_group=fault[1:],door=door.get().tolist())
    print('Queue failures',tests_extra,flush=True)
    stream=cp.cuda.Stream(non_blocking=True)
    count=cp.empty(7,'u4');records=cp.empty((1024,4),'u4')
    pins=cp.empty((N,2),'u4')
    seen=cp.empty(N,'u4');landed=cp.empty(N,'u4')
    stamp=cp.empty((32,4),'u8')
    out_sq=cp.empty((N,4),'u4')
    in_sq=cp.empty_like(out_sq);dev_cq=cp.empty_like(out_sq)
    payload=cp.empty((2*G,256,4),'u4')
    host_sq,map_sq=mapped((N,4));host_cq,map_cq=mapped((N,4))
    host_bell,map_bell=mapped((45163,2));dev_bell=cp.empty_like(map_bell)
    timings=[];aggregate=[];triggers=[];verification=[];sources=[]
    peak=0
    def mem():
        nonlocal peak
        free,total=cp.cuda.runtime.memGetInfo()
        peak=max(peak,total-free)
        assert peak<=7*2**30,peak
    mem()
    for rep in range(2):
        sq,cq,starts,cuts,bells,offsets,sha_list=fixture(rep)
        print('rep',rep,'fixture ready',flush=True)
        sources.append(dict(rep=rep,sha256=sha_list,starts=starts.tolist(),cuts=cuts,offsets=offsets))
        in_sq.set(sq);dev_cq.set(cq);host_cq[:]=cq
        bounds=cp.asarray(starts.astype('u4'))
        cp.cuda.Device().synchronize()
        def capture(host,dynamic,whole):
            dest=map_sq if host else out_sq
            src=map_cq if host else dev_cq
            bell=map_bell if host else dev_bell
            with stream:
                stream.begin_capture()
                for k in range(16):
                    for j in (2*k,2*k+1):
                        n=int(starts[j+1]-starts[j])
                        call('stamp',1,stamp,U(4*j),threads=1)
                        call('submit',n,state,in_sq,dest,pins,U(starts[j]),U(n),U(j+1),U(dynamic))
                        call('publish',(n+255)//256,state,bell,U(offsets[j]),U(n),U(j+1))
                        call('stamp',1,stamp,U(4*j+1),threads=1)
                    for j in (2*k,2*k+1):
                        a=cuts[j];n=cuts[j+1]-a
                        call('stamp',1,stamp,U(4*j+2),threads=1)
                        if whole:call('write_pages',32*n,src,payload,U(a),U(n))
                        call('confirm',n,state,in_sq,src,pins,bounds,seen,landed,U(a),U(n),U(k),U(dynamic))
                        if dynamic:
                            call('charge',36864,state,U(j+1))
                            call('allocate_targets',32,state,U(j+1),threads=32)
                            if j%2:
                                call('page_fixture',2048,state)
                                call('notify_fixture',1,state,threads=1)
                        call('stamp',1,stamp,U(4*j+3),threads=1)
                return stream.end_capture()
        configs=[(0,0,0),(0,1,0),(1,0,0),(1,1,0),(0,1,1)]
        graphs={cfg:capture(*cfg) for cfg in configs}
        exp=None;ops_ref=None
        for trial in range(-1,TRIALS):
            for cfg in (configs if (rep+trial)%2==0 else configs[::-1]):
                host,dynamic,whole=cfg
                state.fill(0);seen.fill(0);landed.fill(0);count.fill(0)
                call('reset',65536,state);cp.cuda.Device().synchronize()
                start,stop=cp.cuda.Event(),cp.cuda.Event()
                t0=time.perf_counter_ns()
                start.record(stream);graphs[cfg].launch(stream);stop.record(stream);stop.synchronize()
                wall=time.perf_counter_ns()-t0
                elapsed=cp.cuda.get_elapsed_time(start,stop)*1e6
                marks=stamp.get().astype('i8')
                mem()
                call('audit',65536,state,count,records)
                status=count.get().tolist()
                assert status[0]==status[1] and not any(status[2:4]+status[5:]),status
                assert cp.min(seen).item()>0 and cp.min(landed).item()>0
                assert bool(status[0])==bool(dynamic)
                if dynamic:
                    ops=records[:status[0]].get().tolist()
                    if ops_ref is None:
                        ops_ref=ops
                        exp,moved=expected(sq,starts,ops)
                        triggers.extend(dict(rep=rep,epoch=e,key=k,target=t) for e,k,t,_ in ops)
                    assert ops==ops_ref and status[4]==moved
                else:assert status[4]==0
                if trial in (-1,TRIALS-1):
                    actual=host_sq if host else out_sq.get()
                    np.testing.assert_array_equal(actual,exp if dynamic else sq)
                    np.testing.assert_array_equal(host_bell if host else dev_bell.get(),bells)
                    if whole:
                        # Last B64 remains in the slots. Sample three words per page.
                        q=cq[cuts[30]:]
                        for word in (0,127,255):
                            result=payload[cp.asarray(q[:,1]),word].get()
                            np.testing.assert_array_equal(result[:,0],q[:,0])
                            assert (result[:,1]==word).all()
                            np.testing.assert_array_equal(result[:,2:],q[:,1:3])
                sq_ns=marks[:,1]-marks[:,0];cq_ns=marks[:,3]-marks[:,2]
                assert (sq_ns>0).all() and (cq_ns>0).all()
                label=dict(rep=rep,trial=trial,host=host,dynamic=dynamic,payload=whole)
                aggregate.append(dict(**label,elapsed_ns=elapsed,wall_ns=wall,sq_ns=int(sq_ns.sum()),cq_ns=int(cq_ns.sum()),
                    relocated=status[4],errors=status[5],triggered=status[0],refs_left=status[6]))
                for j in range(32):
                    timings.append(dict(**label,epoch=j+1,sq_pages=int(starts[j+1]-starts[j]),cq_pages=cuts[j+1]-cuts[j],
                                        sq_begin_ns=marks[j,0],sq_end_ns=marks[j,1],cq_begin_ns=marks[j,2],cq_end_ns=marks[j,3],
                                        sq_ns=sq_ns[j],cq_ns=cq_ns[j]))
            print(rep,trial,'complete',flush=True)
        verification.append(dict(rep=rep,commands_checked=N,ack_checked=N,op_list=ops_ref,relocated=moved,
             bells_checked=len(bells),payload_sampled_pages=N-cuts[30]))
        del graphs,exp
    write(out/'triggers.csv',triggers);write(out/'timing.csv',timings);write(out/'trials.csv',aggregate)
    table={(r['rep'],r['epoch'],r['dynamic'],r['trial']):r for r in timings if not r['host'] and not r['payload'] and r['trial']>=0}
    fees=[]
    for rep in (0,1):
        for epoch in range(1,33):
            row=dict(rep=rep,epoch=epoch)
            for column,label in [('sq_ns','publish'),('cq_ns','cq')]:
                diffs=[int(table[rep,epoch,1,t][column]-table[rep,epoch,0,t][column]) for t in range(TRIALS)]
                med=statistics.median(diffs)
                row[label+'_extra_ns']=max(0,med);row[label+'_signed_ns']=med
            fees.append({k:row[k] for k in ("rep","epoch","publish_extra_ns","cq_extra_ns","publish_signed_ns","cq_signed_ns")})
    write(out/'cost.csv',fees)
    result=dict(peak_bytes=peak,control_bytes=state.nbytes,proofs=verification,inputs=sources,
                cuda=cp.cuda.runtime.runtimeGetVersion(),cupy=cp.__version__,numpy=np.__version__,
                fault_test=tests,queue_faults=tests_extra,device_final=nvidia('--query-gpu=memory.used,temperature.gpu,utilization.gpu,clocks.sm,clocks.mem'))
    (out/'stats.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
