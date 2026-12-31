"""Read-only replay on pinned E047 SG3. Use E050 SQ and CQ tariff and serial dependency convention."""
from record import *
import numpy as np, time, tempfile
P=ROOT/'experiments/E046_motivation-sg3/results/price-002/raw/prices.json'
exe=ROOT/'experiments/E047_h200-comparison/results/build-001/raw/replay'
def checked(f):
    root=next(d for d in f.parents if (d/'run.json').exists())
    info=json.loads((root/'run.json').read_text())
    assert info['status']=='completed' and info['raw_sha256'][rel(f)]==sha(f),f
    return f
checked(P);checked(exe)
p=json.loads(P.read_text());sizes=np.array([x['n'] for x in p])
def price(n,name):
    local=np.array([np.median(z[name]) for z in p])
    # Control-sized kernels retain the small grid floor. Charge measured bytes as well.
    ratio=np.clip((67/14.56128)*24/132*np.minimum((sizes+255)//256,132)/np.minimum((sizes+255)//256,24),1,67/14.56128)
    cost=np.minimum(local,np.maximum(1,local/ratio))
    rem=n%524288
    return n//524288*cost[-1]+(rem!=0)*np.interp(rem,sizes,cost)

def npz(f):
    with np.load(checked(f),allow_pickle=False) as z:
        return {a:z[a] for a in z.files if a in fields}
fields=set('method config recall cuts batch shared_bytes private_bytes pages spans pre_us post_us source_trace point B max_pages invalid useful_bytes'.split())
def pages(a):
    if 'pages' in a:return a['pages']
    sp=a['spans'].astype(np.int64)
    assert sp.shape[1]==2 and sp.min()>=0 and sp[:,1].min()>0
    c=sp[:,1].cumsum()
    v=np.ones(int(c[-1]),np.uint32);v[0]=sp[0,0]
    v[c[:-1]]=(1+sp[1:,0]-sp[:-1].sum(1)).astype(np.uint32)
    v.cumsum(out=v,dtype='u4')
    assert np.array_equal(v[c-1],sp.sum(1)-1)
    return v
def replay(f,out):
    start=time.monotonic()
    a=npz(f)
    B=int(a['B']);nb=(1023+B)//B
    name=f.stem
    alg=str(a['method']);cfg=str(a['config']);point=name.rsplit('_b',1)[0]
    assert name==f'{point}_b{B}' and str(a.get('point',point))==point
    assert alg!='bang' or B==160
    hits=round(float(a['recall'])*10240);assert 0<hits<=10240 and abs(hits/10240-float(a['recall']))<1e-10
    md=dict(input=rel(f),input_sha=sha(f),method=alg,config=cfg,point=point,recall=hits/10240,hits10=hits,shared=int(a['shared_bytes']),private=int(a['private_bytes']),b=B,w=1,clock=rel(exe),clock_sha=sha(exe),price=rel(P),price_sha=sha(P))
    assert min(md['shared'],md['private'])>=0
    if int(a.get('invalid',0)):
        peak=int(a.get('max_pages',0))
    else:
        c=np.asarray(a['cuts'],np.int64);b=np.asarray(a['batch'],np.int64);n=np.diff(c)
        assert len(n)==len(b) and c[0]==0 and n.min()>0 and np.all(np.diff(b)>=0)
        assert np.array_equal(np.unique(b),np.arange(nb))
        peak=int(n.max())
        md.update(pages=int(c[-1]),rounds=len(n))
    md['sqcq']=32*peak
    md['bytes']=md['shared']+md['private']+md['sqcq']
    if md['bytes']>7*2**30:
        md.update(status='vram')
        (out/(name+'.meta.json')).write_text(json.dumps(md,indent=2))
        print(name,'vram',md['bytes'],flush=True)
        return
    assert not int(a.get('invalid',0)),md
    if 'useful_bytes' in a:md.update(useful=int(a['useful_bytes'].sum()))
    if 'pages' not in a and 'spans' not in a:
        src=ROOT/str(a['source_trace']);o=npz(src)
        for key in ['cuts','batch']:assert np.array_equal(o[key],a[key])
        md.update(source_trace=rel(src),source_sha=sha(src))
    else:o=a
    data=pages(o)
    assert data.ndim==1 and len(data)==c[-1] and data.min()>=0 and data.max()<2**27
    data=data.astype(np.uint32,copy=False)
    sq=price(n,'sq');cq=price(n,'cq')
    pre=a['pre_us'].astype('f8');post=a['post_us'].astype('f8')
    assert all(x.shape==b.shape and np.isfinite(x).all() and x.min()>=0 for x in [pre,post,sq,cq])
    fields2=[n,b];expected=0
    for cost in (pre+sq,np.zeros(len(n)),post+cq):
        ticks=np.rint(cost*3e6).astype(np.int64)
        fields2.extend([ticks,ticks]);expected+=int(ticks.sum())
    name=f.stem
    tab=out/(name+'.txt')
    np.savetxt(tab,np.column_stack(fields2),fmt='%d')
    with tempfile.NamedTemporaryFile(dir=out) as raw:
        for k in range(0,len(data),2**20):
            v=data[k:k+2**20]
            packed=((v>>4)<<6)|(v&15)
            assert np.array_equal(v,(packed>>6)*16+(packed&15))
            packed.tofile(raw)
        raw.flush()
        assert os.fstat(raw.fileno()).st_size==4*len(data)
        md.update(packed_sha=sha(Path(raw.name)),table_sha=sha(tab),app_us=float((pre+post).sum()),sq_us=float(sq.sum()),cq_us=float(cq.sum()))
        buf=subprocess.check_output([exe,tab,raw.name,'1','fast'])
    (out/(name+'.json')).write_bytes(buf)
    v=json.loads(buf);t=np.array(v['batches'],dtype='i8')
    assert v['gpu']==v['nominal']==expected and v['pages']==v['sense']+v['hits']==len(data) and v['rx']==4096*len(data)
    assert 0<v['peak_qd']<=20000 and v['wire_sum_ps']==21334*len(data)
    assert t.shape==(nb,2) and t[0,0]==0 and t[-1,1]==v['wall'] and np.array_equal(t[1:,0],t[:-1,1])
    assert 0<=v['wall']-expected-v['live_time']<=2*len(n)
    weights=np.minimum(B,1024-np.arange(nb)*B)
    lat=np.repeat((t[:,1]-t[:,0])/3e9,weights)
    assert len(lat)==1024
    md.update(status='pass' if lat.mean()<=10 else 'latency',full_mean_ms=float(((t[:,1]-t[:,0])/3e9)[weights==B].mean()))
    md.update(qps=1024*3e12/v['wall'],mean_ms=float(lat.mean()),p99_ms=float(np.percentile(lat,99)),device_us=(v['wall']-expected)/3e6,wall_us=v['wall']/3e6)
    (out/(name+'.meta.json')).write_text(json.dumps(md,indent=2))
    print(name,hits,round(md['qps'],2),len(data),f'{time.monotonic()-start:.2f}s',flush=True)
if __name__=='__main__':
    src,pattern,part,parts,dest=sys.argv[1:]
    # Greedy deterministic load balancing by page count, with one lock per lane.
    jobs=[]
    for f in sorted((E/'results'/src/'raw').glob(pattern)):
        with np.load(f) as z:jobs.append((int(z['cuts'][-1]) if 'cuts' in z else 0,f))
    assert jobs
    lanes=[[] for _ in range(int(parts))]
    load=[0]*len(lanes)
    for size,f in sorted(jobs,reverse=True):
        j=load.index(min(load));lanes[j].append(f);load[j]+=max(size,50000)
    print(src,pattern,part,parts,load,flush=True)
    for f in lanes[int(part)]:replay(f,Path(dest))
