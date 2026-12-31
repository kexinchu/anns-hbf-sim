"""One reservation for the ragged-batch GPU measurements, replay traces and GPU FTL."""
import subprocess,sys
from ivf_trace import *
CODE=BASE/'code'
RUNS=BASE/'results'
PREV=RUNS/'ivf-trace-001/raw/traces'
SHAPES=(96,112,120)
NSYS='build/laion-ivf/tools/nsight/opt/nvidia/nsight-systems/2026.5.2/bin/nsys'
def call(*args):
    print('exec',*args,flush=True)
    subprocess.run(args,check=True)

def measure(raw):
    for job in ['scan','app']:
        for style in ['plain','profile']:
            target=raw/(style+'-'+job)
            target.mkdir()
            cmd=[sys.executable,'-Bu',CODE/'ivf_edge_cal.py',target,job,style]
            if style=='profile':
                cmd=[NSYS,'profile','--sample=none','--cpuctxsw=none','--trace=cuda,nvtx',
                     '--cuda-graph-trace=node','--export=sqlite','--stats=false','-o',target/'gpu',*cmd]
            call(*cmd)

def trace(b,method,cands,base,tail,short,traffic_per_q,model,mem,scratch):
    width,stop=(256,256) if method=='ivf' else (32,96)
    nr=1+stop//width
    cuts=base['cuts']
    starts=np.arange(0,N,b)
    sizes=np.diff(np.r_[starts,N]).astype('i4')
    assert sizes[-1]==tail['B'] and (sizes[:-1]==b).all() and int(sizes.sum())==N
    assert np.array_equal(tail['answers'],base['answers']) and base['hits'].sum()==9758
    pages=[]; useful=[]; long=[]; landing=0
    for i,n in zip(starts,sizes):
        # Original p350 r0 B4 cold unions, unmodified. Every boundary is a multiple of four.
        i,n=int(i),int(n)
        assert i%4==n%4==0
        cold=np.unique(np.concatenate([base['pages'][cuts[g*nr]:cuts[g*nr+1]] for g in range(i//4,(i+n)//4)]))
        assert cold.min()>=RAW+HOT//8
        pages.append(cold)
        seen=np.empty(0,dtype='i8')
        ids=cands[i:i+n,:stop]
        for j in range(nr-1):
            p=np.unique(ids[:,j*width:(j+1)*width]//4)
            pages.append(np.setdiff1d(p,seen,assume_unique=True))
            seen=np.union1d(seen,p)
        assert np.array_equal(np.unique(ids//4),seen)
        landing=max(landing,len(cold),len(seen))
        useful.append(np.unique(ids).size*1024)
        h=short[i:i+n]
        long.append(np.unique(h[h>=HOT]).size*512)
    np.testing.assert_array_equal(np.concatenate(pages[-nr:]),tail['pages'][tail['cuts'][-nr-1]:])
    assert useful[-1]==tail['useful_bytes'][-1] and long[-1]==tail['long_bytes'][-1]
    stage={k:np.zeros((len(sizes),nr),'f8') for k in tail if k.endswith('_us') or k in ['pre_bytes','post_bytes','overlap_bytes']}
    def add(label,j,price,by):
        stage[label+'_us'][:-1,j]=price[0]
        stage[label+'_host_us'][:-1,j]=price[1]
        stage[label+'_bytes'][:-1,j]=by
    add('pre',0,model[b,'short']+model[b,'cold'],np.add.reduceat(traffic_per_q,starts)[:-1]+30720*512*4)
    add('post',0,model[b,'decode'],b*512*512+30720*512*4)
    for j in range(nr-1):
        add('pre',j+1,model[b,f'plan{width}r{j}'],b*width*32)
        add('post',j+1,model[b,f'score{width}r{j}'],b*width*1040)
    # Correctly priced tail from the last queries, not a prorated full batch.
    for k in stage:
        stage[k][-1]=tail[k][-nr:]
        assert np.isfinite(stage[k]).all() and (stage[k]>=0).all()
    private=landing*4096+b*(512*4+512*(8+4+4)+256*(8+4)+10*8*2+8)+20
    shared=max(mem[b]+scratch[b],int(tail['shared_bytes']))
    assert private>=int(tail['private_bytes'])
    c=np.r_[np.int64(0),np.cumsum([len(x) for x in pages],dtype='i8')]
    cmd=int(np.diff(c).max())*32
    assert np.diff(c).min()>0
    z=dict(method=method,B=b,batch_size=sizes,recall=base['recall'],pages=np.concatenate(pages).astype('u4'),cuts=c,
        batch=np.repeat(np.arange(len(sizes),dtype='i4'),nr),useful_bytes=np.array(useful,dtype='i8'),
        long_bytes=np.array(long,dtype='i8'),shared_bytes=shared,private_bytes=private,
        landing_pages=landing,answers=base['answers'],hits=base['hits'],**{k:v.ravel() for k,v in stage.items()})
    app=sum(stage[k+'_us'].sum(1) for k in ['pre','overlap','post'])
    info=dict(method=method,B=b,full_batches=len(sizes)-1,tail=int(sizes[-1]),hits=int(base['hits'].sum()),
        cold_pages_q=np.diff(c)[::nr].sum()/N,raw_pages_q=np.diff(c).reshape(-1,nr)[:,1:].sum()/N,
        useful_bytes_q=sum(useful)/N,native_peak=mem[b],scratch=scratch[b],shared=shared,private=private,
        queue=cmd,max_w=(7*2**30-shared)//(private+cmd),scan_us=model[b,'short'][0],full_us=app[0],
        tail_us=app[-1],query_weighted_us=np.average(app,weights=sizes))
    return z,info

def write(raw):
    model,mem,scratch=fit(raw,raw/'plain-scan',raw/'profile-scan',raw/'plain-app',raw/'profile-app')
    short_path=RUNS/'ivf-scan-002/raw/short.npy'
    checked=RUNS/'ivf-app-002/raw/verified.npz'
    short=np.load(short_path)
    traffic_per_q=traffic()
    paths=[short_path,checked,DATA/'30m.centers.npy',Path('build/tier-frontier/rummy/30m.index.npz'),Path('build/laion-ivf/graph-v1/query.npy')]
    out=raw/'traces';out.mkdir();summary=[]
    for method,w in [('ivf',256),('fusion',32)]:
        src=ARCH/f'30m.p350.w{w}.n1024.npz'
        basepath=PREV/f'{method}_b4.npz'
        paths.extend([src,basepath])
        base=dict(np.load(basepath));cands=np.load(src)['candidates'][:N]
        np.testing.assert_array_equal(base['answers'],np.load(checked)['answer'+str(w)])
        for b in SHAPES:
            path=PREV/f'{method}_b{N%b}.npz';paths.append(path)
            z,row=trace(b,method,cands,base,dict(np.load(path)),short,traffic_per_q,model,mem,scratch)
            with (out/f'{method}_b{b}.npz').open('xb') as f:np.savez(f,**z)
            summary.append(row)
            print(row,flush=True)
    table(raw/'overview.csv',summary)
    (raw/'inputs.json').write_text(json.dumps({str(p):digest(p) for p in paths},indent=2))
    call(sys.executable,'-Bu',CODE/'queue47.py',raw,out)
    assert all((raw/(p.stem+'.json')).exists() for p in out.glob('*.npz'))
if __name__=='__main__':
    raw=Path(sys.argv[1]).resolve()
    measure(raw)
    write(raw)
