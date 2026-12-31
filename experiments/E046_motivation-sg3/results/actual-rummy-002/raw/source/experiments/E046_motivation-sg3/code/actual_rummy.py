"""Collect actual GPU kernel bills and answers on all E028 supplementary list groups.
The off-clock fixture is read in physical order. SG3 replays the original request order.
"""
import inspect,sys,os,json,time
from pathlib import Path
from record import E,sha
from trace_ivf import TIER
import numpy as np
sys.path.insert(0,str(TIER))
import rummy_frontier as mod
from rummy_frontier import cp,I32,BATCH,GROUP_PAGES,now
out=Path(sys.argv[1]);start=time.time()
# Split the repository's native request at its explicit timer boundaries.
code=inspect.getsource(mod.Benchmark.request)
def body(a,b):
    lines=code[code.index(a):code.index(b,code.index(a))].splitlines()
    return '\n'.join(x[4:] for x in lines)
pre='def prep(self,start,p):\n'+body('        t = now()', '        # Bring')+'\n    return pre,probed,unique,meta,groups\n'
ker='def score(self,buf,lo,hi,max_rows):\n    compute=[]\n'+('\n'.join(x[4:] for x in body('            t = now()','        t = now()\n        self.top(').splitlines()))+'\n    return compute[0]\n'
post='def reduce(self,unique):\n'+body('        t = now()\n        self.top(','        hit = (')+'\n    return post,answer\n'
(out/'timed.py').write_text(pre+ker+post)
scope=dict(vars(mod));exec(pre+ker+post,scope)
prep,score,reduce=[scope[x] for x in ['prep','score','reduce']]
src=E/'results/rummy-est-001/raw/traces'
ref=np.load(E/'results/rummyroute-001/raw/route.npz')
s=mod.Benchmark(30,480)
# A staging tile plus the unmodified kernel buffers and partials all fit the same cap.
cap=3*1024**2
tile=cp.empty((cap,512),'f2')
temp=cp.cuda.alloc_pinned_memory(64<<20)
host=np.frombuffer(temp,'f2').reshape(-1,512)
peak=0
def check():
    global peak
    free,total=cp.cuda.runtime.memGetInfo();peak=max(peak,total-free)
    assert peak<=7*2**30,peak
    return peak
for _ in range(4):prep(s,0,300)
tasks=[];items={};outputs={}
paths=sorted(src.glob('*.npz'))
for path in paths:
    with np.load(path) as z:
        p=int(str(z['config']).split('=')[1])
        cuts,bat,pages=z['cuts'],z['batch'],z['pages']
        saved=float(z['recall'])
    preds=ref['p'+str(p)]
    data=dict(pre_us=np.zeros(256),post_us=np.zeros(256),answers=np.empty((1024,10),'i4'),
              compute_us=np.zeros(len(bat)),trace_sha=sha(path),recall=saved)
    offsets=np.r_[0,np.bincount(bat).cumsum()]
    outputs[p]=data
    for b in range(256):
        dur,sel,uniq,meta,groups=prep(s,b*4,p)
        np.testing.assert_array_equal(np.sort(sel,axis=1),np.sort(preds[4*b:4*b+4],axis=1))
        data['pre_us'][b]=1000*dur
        assert len(groups)==offsets[b+1]-offsets[b]
        d,i=cp.empty_like(s.partial_d),cp.empty_like(s.partial_i)
        items[p,b]=(uniq,meta,cp.asarray(meta),d,i)
        for j,(lo,hi,m,n) in enumerate(groups):
            ix=offsets[b]+j
            actual=pages[cuts[ix]:cuts[ix+1]]
            a=meta[lo:hi,0]//4;l=(meta[lo:hi,1]+3)//4
            assert sum(l)==n==len(actual)
            assert np.array_equal(actual,np.arange(n)+np.repeat(a.astype('i8')-meta[lo:hi,3]//4,l))
            tasks.append((int(a[0])*4,int(a[-1]+l[-1])*4,p,b,ix,j,lo,hi,m,n))
    del pages
print('prepared',len(tasks),'max span GiB',max(y-x for x,y,*_ in tasks)/2**20,'peak',check(),flush=True)
def bind(p,b):
    uniq,meta,s.meta,s.partial_d,s.partial_i=items[p,b]
    return uniq,meta
base=end=-1;loads=0
for idx,(a,e,p,b,ix,j,lo,hi,m,n) in enumerate(sorted(tasks)):
    if a<base or e>end:
        base=a;end=min(base+cap,len(s.raw))
        assert e<=end
        for k in range(a,end,len(host)):
            nn=min(end-k,len(host))
            host[:nn]=s.raw[k:k+nn]
            tile[k-base:k-base+nn].set(host[:nn]);s.sync()
        loads+=end-base
        print('groups',idx,'loaded GB',loads*1024/1e9,'elapsed',round(time.time()-start,2),'peak',check(),flush=True)
    uniq,meta=bind(p,b)
    buf=s.buffers[j%2];s.gq.set(s.queries[4*b:4*b+4])
    for srcrow,count,mask,dest in meta[lo:hi]:
        srcrow=int(srcrow);nrow=(int(count)+3)//4*4
        assert base<=srcrow and srcrow+nrow<=end and int(dest)+nrow<=4*n
        cp.cuda.runtime.memcpyAsync(buf.data.ptr+int(dest)*1024,tile.data.ptr+(srcrow-base)*1024,
                                    nrow*1024,cp.cuda.runtime.memcpyDeviceToDevice,0)
    s.sync()
    if idx==0:
        for _ in range(4):score(s,buf,lo,hi,m)
    outputs[p]['compute_us'][ix]=1000*score(s,buf,lo,hi,m)
check()
for p,d in outputs.items():
    for b in range(256):
        uniq,meta=bind(p,b)
        if b==0:reduce(s,uniq)
        ms,ans=reduce(s,uniq)
        d['post_us'][b]=1000*ms
        d['answers'][4*b:4*b+4]=ans
    ans=d['answers']
    hits=(ans[:,:,None]==s.truth[:,None,:]).any(1)
    expect=(ref['p'+str(p)][:,:,None]==ref['truth_lists'][:,None,:]).any(1)
    assert np.array_equal(hits,expect) and hits.mean()==d['recall']
    assert (np.diff(np.sort(ans),axis=1)>0).all() and (ans>=0).all() and (ans<30000000).all()
    assert (d['compute_us']>0).all()
    print('verified',p,hits.sum(),d['compute_us'].mean(),flush=True)
    np.savez(out/f'p{p}.npz',**d)
(out/'info.json').write_text(json.dumps(dict(peak=check(),loads_bytes=loads*1024,groups=len(tasks),sources={str(f):sha(f) for f in [TIER/'rummy_frontier.py',TIER/'rummy_scan.cu',E/'results/rummyroute-001/raw/route.npz']})))
