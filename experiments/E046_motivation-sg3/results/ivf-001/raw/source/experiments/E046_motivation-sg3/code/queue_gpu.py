from build import *
import numpy as np
import cupy as cp
out=Path(sys.argv[1])
big=BIG/out.parent.name;big.mkdir()
kernel=cp.RawModule(code=(S/'gpu_ftl.hpp').read_text()+'\n'+(E/'code/queue.cu').read_text(),options=('--std=c++17',))
pub,ack=[kernel.get_function(n) for n in ('submit','complete')]
st=cp.cuda.Stream(non_blocking=True)
def prepare(p,c):
    sizes=np.diff(c)
    assert c[0]==0 and c[-1]==len(p) and sizes.min()>0 and sizes.max()<=524288 and p.max()<(1<<27)
    n=(sizes+255)//256
    r=np.repeat(np.arange(len(n),dtype=np.uint32),n)
    f=(np.arange(len(r))-(n.cumsum()-n)[r])*256
    a,b,u,v=map(lambda a:cp.asarray(a,dtype=cp.uint32),[p,c,r,f])
    sq=cp.empty((len(p),4),cp.uint32)
    bells,cq=cp.zeros(len(r),cp.uint32),cp.zeros(len(r),cp.uint32)
    err=cp.zeros(1,cp.uint32)
    def send():pub((len(r),),(256,),(a,b,u,v,sq,bells))
    def receive():ack((len(r),),(256,),(sq,b,u,v,bells,cq,err))
    def check():
        st.synchronize()
        assert int(err.get()[0])==0 and int(cp.sum(cq).get())==len(p) and bool(cp.all(bells==cq))
    return send,receive,check,sq
def price(fn):
    fn();st.synchronize()
    st.begin_capture()
    for _ in range(64):fn()
    graph=st.end_capture()
    a,b=cp.cuda.Event(),cp.cuda.Event()
    for _ in range(5):graph.launch(st)
    times=[]
    for _ in range(11):
        a.record(st);graph.launch(st);b.record(st);b.synchronize()
        times.append(cp.cuda.get_elapsed_time(a,b)*1000/64)
    return times
with st:
    if sys.argv[2]=='price':
        trials=[]
        for n in [1,4,32,128,256,512,1024,2048,4096,8192,16384,24576,32768,40960,49152,65536,81920,98304,131072,196608,262144,524288]:
            send,rec,check,sq=prepare(np.arange(n,dtype=np.uint32),np.array([0,n]))
            a=price(send);b=price(rec);check()
            trials.append(dict(n=n,sq=a,cq=b))
            print(n,np.median(a),np.median(b),flush=True)
        (out/'prices.json').write_text(json.dumps(trials,indent=2))
    else:
        receipt={}
        for run in sys.argv[2:]:
            src=E/'results'/run
            assert json.loads((src/'run.json').read_text())['status']=='completed'
            files=sorted((src/'raw/traces').glob('*.npz'));assert files
            for path in files:
                with np.load(path) as z:
                    p=z['pages'];c=z['cuts'].astype(np.int64)
                    method=str(z['method'])
                batch=np.arange(len(c)-1)
                # Split captures only between rounds, keeping global epoch and offset on disk.
                # This is offline trace storage, not an in-flight memory allocation.
                dst=big/(path.stem+'.sq')
                with dst.open('xb') as f:
                    i=0
                    while i<len(c)-1:
                        j=np.searchsorted(c,c[i]+8_000_000,'right')-1
                        assert j>i
                        send,rec,check,sq=prepare(p[c[i]:c[j]],c[i:j+1]-c[i])
                        send();rec();check()
                        sq[:,3]+=np.uint32(i)
                        if i%2: sq[:,1]^=np.uint32(524288)
                        h=sq.get()
                        assert np.array_equal(h[:,0]//64*16+(h[:,2]&15),p[c[i]:c[j]])
                        h.tofile(f)
                        del sq,send,rec,check,h
                        i=j
                assert dst.stat().st_size==16*len(p)
                receipt[str(path)]=dict(trace_sha=sha(path),cmd=str(dst),sq_sha=sha(dst),rounds=len(batch),pages=len(p))
                print(path.stem,len(p),len(batch),flush=True)
        (out/'sq.json').write_text(json.dumps(receipt,indent=2))
(out/'env.json').write_text(json.dumps(dict(cupy=cp.__version__,cuda=cp.cuda.runtime.runtimeGetVersion(),header=sha(S/'gpu_ftl.hpp'))))
