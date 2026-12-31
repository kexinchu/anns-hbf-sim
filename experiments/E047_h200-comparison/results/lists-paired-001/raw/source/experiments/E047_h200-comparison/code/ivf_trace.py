"""Frozen E046 candidate replay with native kernel-by-kernel H200 projection."""
import sys,json,hashlib,sqlite3,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
BASE=Path(__file__).resolve().parents[1]
E46=BASE.parent/'E046_motivation-sg3/results/ivf-001/raw/traces'
DATA=Path('build/laion-ivf/scale/data')
ARCH=Path('build/tier-frontier/ivf')
R=67/14.56128
N=1024
BATCHES=[1,2,4,8,16,32,64,128,256,512,1024]
HOT=6_500_000
RAW=7_500_000
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(dest,rows):
    with dest.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def profile(path):
    con=sqlite3.connect('file:'+str(path)+'?mode=ro&immutable=1',uri=True)
    ranges=con.execute("select text,start,end from NVTX_EVENTS where text like 'ivf.%'").fetchall()
    hasmem=con.execute("select 1 from sqlite_master where name='CUPTI_ACTIVITY_KIND_MEMSET'").fetchone()
    kernels=con.execute('''select k.start,k.end,s.value,k.gridX*k.gridY*k.gridZ
          from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start''').fetchall()
    starts=np.asarray([k[0] for k in kernels])
    if hasmem:
        memsets=con.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMSET order by start").fetchall()
    else:memsets=[]
    mstart=np.asarray([k[0] for k in memsets])
    result=[]
    for label,t0,t1 in ranges:
        _,b,stage,first=label.split('.')
        device=scaled=core=0.
        names=[]
        for s,e,name,grid in kernels[np.searchsorted(starts,t0):np.searchsorted(starts,t1)]:
            assert e<=t1
            us=(e-s)/1000
            names.append(name)
            if name=='exact':core+=us
            else:
                speed=min(R,max(1.,R*24/132*min(132,grid)/min(24,grid)))
                device+=us
                scaled+=min(us,max(1.,us/speed))
        for s,e in memsets[np.searchsorted(mstart,t0):np.searchsorted(mstart,t1)]:
            us=(e-s)/1000
            device+=us;scaled+=us/R
        assert names and (core>0)==stage.startswith(('score','hot')),(label,names)
        result.append(dict(b=int(b),stage=stage,first=int(first),instrumented_us=(t1-t0)/1e3,other_us=device,scaled_other_us=scaled,distance_us=core,kernels=len(names),names=','.join(names)))
    con.close()
    return result

def fit(raw,scan,pscan,app,papp):
    measurements=defaultdict(list)
    mem={}
    for m in json.loads((scan/'scan.json').read_text()):
        measurements[m['b'],'short'].extend(m['wall_us'])
        mem[m['b']]=m['shared_raw']
    calib=json.loads((app/'app.json').read_text())
    for m in calib['monitor']:
        for item in m['rows']:measurements[item['b'],item['stage']].append(item['wall_us'])
    device=defaultdict(list)
    samples=profile(pscan/'gpu.sqlite')+profile(papp/'gpu.sqlite')
    table(raw/'ranges.csv',samples)
    for row in samples:
        device[row['b'],row['stage']].append([row[k] for k in ['other_us','scaled_other_us','distance_us']])
    fitrows=[]
    model={}
    for (b,tag),wall in measurements.items():
        median=float(np.median(wall))
        other,scaled,core=np.median(device[b,tag],axis=0)
        frac=min(1.,median/(other+core))
        host=max(0.,median-other-core)
        distance=0.
        if tag.startswith('score'):
            hot=np.median(device[b,'hot'+tag[5:]],axis=0)[2]
            rows=b*int(tag[5:].split('r')[0])
            distance=max(min(core,hot)*frac/R,core*frac*250.5/4800,rows*1040/4.8e6)
        elif tag.startswith('hot'):continue
        target=host+frac*scaled+distance
        model[b,tag]=np.array([target,host])
        fitrows.append(dict(B=b,stage=tag,plain_n=len(wall),profile_n=len(device[b,tag]),wall_us=median,device_us=other+core,host_us=host,scale_clip=frac,distance_source_us=core,distance_target_us=distance,target_us=target))
    table(raw/'calibration.csv',fitrows)
    # Carry actual native pool growth. Application scratch beyond its index,
    # landing and persistent per-lane storage is reusable by a serialized GPU.
    # Debit two live FP32 centroid matrices plus 24 B/row for key,
    # flag, dense rank and auxiliary sort storage even if they fit into
    # resident allocator slack. Also cover any larger retained pool.
    live0=min(m['cupy_used'] for m in json.loads((scan/'scan.json').read_text()))
    scratch={m['b']:max(m['b']*(30720*8+512*24),
                         m['pool']-m['landing']-live0,
                         m['resident']-m['landing']-calib['start']) for m in calib['monitor']}
    return model,mem,scratch

def recover(raw,scan,arch):
    coldper=[]
    short=np.load(scan/'short.npy')
    mismatches=[]
    for j,h in enumerate(short.reshape(-1,4,512)):
        submitted=arch['pages'][arch['offsets'][3*j]:arch['offsets'][3*j+1]]
        observed=[np.unique(row[row>=HOT]//8+RAW) for row in h]
        delta=[len(np.setdiff1d(p,submitted)) for p in observed]
        missing=np.setdiff1d(submitted,np.concatenate(observed))
        if max(delta):
            assert np.count_nonzero(delta)==1
            i=int(np.argmax(delta))
            observed[i]=np.union1d(np.intersect1d(observed[i],submitted),missing)
            q=j*4+i
            # Pages proven necessary by the archived top-256 also belong to q.
            exact=arch['candidates'][q]
            observed[i]=np.union1d(observed[i],exact[exact>=HOT]//8+RAW)
            mismatches.append(dict(query=q,batch4=j,added=len(missing),removed=max(delta),inferred_pages=len(observed[i])))
        np.testing.assert_array_equal(np.unique(np.concatenate(observed)),submitted)
        coldper+=observed
    table(raw/'singleton-recovery.csv',mismatches)
    assert set(str(x['batch4']) for x in mismatches)==set(json.loads((scan/'short.json').read_text()))
    return coldper,short

def traffic():
    # Count packed 1-bit short codes and their row labels on the routed lists.
    with np.load('build/tier-frontier/rummy/30m.index.npz') as f:
        sizes,rot=f['sizes'],f['rotation']
    centers=np.load(DATA/'30m.centers.npy')
    q=np.load('build/laion-ivf/graph-v1/query.npy')[:N]
    d=np.sum(centers*centers,axis=1)-2*((q@rot)@centers.T)
    select=np.argpartition(d,349,axis=1)[:,:350]
    return sizes[select].sum(1,dtype='i8')*72

def make(method,b,source,coldq,short,scan_hbm,models,mem,scratch):
    width,stop=(256,256) if method=='ivf' else (32,96)
    nround=1+stop//width
    cands=source['candidates'][:N]
    answers=source['answers'][:N]
    assert np.all(source['scanned'][:N]==stop)
    gt=np.load(DATA/'30m.gt.npy')[256:N+256,:10]
    hit=(answers[:,:,None]==gt[:,None,:]).any(2).sum(1)
    assert hit.sum()==9758
    assert np.all((answers[:,:,None]==cands[:,None,:stop]).any(2))
    assert np.all(np.diff(np.sort(cands,axis=1),axis=1)>0)
    pages=[]
    useful=[]
    long=[]
    batches=N//b
    stats={f'{k}_{suffix}':np.zeros((batches,nround),dtype='f8')
        for suffix in ['us','host_us','bytes'] for k in ['pre','overlap','post']}
    sb=b if b<=128 else 64
    ab=min(b,256)
    def cost(name):
        chunk=sb if name=='short' else ab
        return models[chunk,name]*(b//chunk)
    def add(label,j,c,traffic):
        stats[label+'_us'][:,j]=c[0]
        stats[label+'_host_us'][:,j]=c[1]
        stats[label+'_bytes'][:,j]=traffic
    # Native scan, then the first cold-code request. No advance progress
    # credited across any dependent stage within a batch.
    add('pre',0,cost('short')+cost('cold'),scan_hbm.reshape(batches,b).sum(1)+(b//sb)*30720*512*4)
    add('post',0,cost('decode'),b*512*512+(b//ab)*30720*512*4)
    landing=0
    for j in range(nround-1):
        add('pre',j+1,cost(f'plan{width}r{j}'),b*width*32)
        add('post',j+1,cost(f'score{width}r{j}'),b*width*1040)
    for i in range(0,N,b):
        cold=np.unique(np.concatenate(coldq[i:i+b]))
        pages.append(cold)
        seen=np.array([],dtype='i8')
        ids=cands[i:i+b,:stop]
        for j in range(nround-1):
            p=np.unique(ids[:,j*width:(j+1)*width]//4)
            fresh=np.setdiff1d(p,seen,assume_unique=True)
            pages.append(fresh)
            seen=np.union1d(p,seen)
        assert len(seen)==len(np.unique(ids//4))
        landing=max(landing,len(cold),len(seen))
        useful.append(np.unique(ids).size*1024)
        # Supplemental long-code estimate only. The exact charged transfer is
        # 4 KiB per recorded cold page for every B>=4.
        h=short[i:i+b]
        long.append(np.unique(h[h>=HOT]).size*512)
    cmds=max(map(len,pages))*32
    cuts=np.r_[np.int64(0),np.cumsum([len(x) for x in pages],dtype='i8')]
    private=landing*4096+b*(512*4+512*(8+4+4)+256*(8+4)+10*8*2+8)+20
    # Retain allocation slack in the process-wide measured high water. This
    # intentionally errs on the side of charging temporary work twice.
    shared=mem[sb]+scratch[ab]
    z=dict(method=method,B=b,recall=float(hit.mean()/10),pages=np.concatenate(pages).astype('u4'),cuts=cuts,
        batch=np.repeat(np.arange(batches,dtype='i4'),nround),
        useful_bytes=np.array(useful,dtype='i8'),long_bytes=np.array(long,dtype='i8'),
        shared_bytes=shared,private_bytes=private,landing_pages=landing,answers=answers,hits=hit,
        **{k:v.ravel() for k,v in stats.items()})
    assert np.all(np.diff(cuts)>0)
    if b==4:
        with np.load(E46/f'{method}_p350_r0.npz') as old:
            for key in ('pages','cuts','batch','recall'):np.testing.assert_array_equal(z[key],old[key])
            np.testing.assert_array_equal(z['useful_bytes'],old['useful_raw_bytes'])
    info=dict(method=method,B=b,native_chunk=sb,price_chunk=ab,recall=z['recall'],cold_per_q=np.diff(cuts)[::nround].sum()/N,
        raw_per_q=np.diff(cuts).reshape(-1,nround)[:,1:].sum()/N,full_bytes_per_q=np.mean(useful)/b,
        landing_pages=landing,shared_bytes=shared,private_bytes=private,queue_bytes=cmds,
        max_w=(7*2**30-shared)//(private+cmds),scan_us=cost('short')[0],decode_us=cost('decode')[0],
        app_us=sum(stats[s+'_us'].sum() for s in ('pre','overlap','post'))/batches,
        host_us=sum(stats[s+'_host_us'].sum() for s in ('pre','overlap','post'))/batches)
    return z,info

def main(raw,scan,pscan,app,papp):
    sources=[ARCH/f'30m.p350.w{w}.n1024.npz' for w in [256,32]]
    paths=[*sources,DATA/'30m.gt.npy',DATA/'30m.centers.npy',Path('build/laion-ivf/graph-v1/query.npy'),
        Path('build/tier-frontier/rummy/30m.index.npz'),scan/'short.npy',scan/'short.json',scan/'scan.json',app/'app.json',app/'verified.npz',
        pscan/'gpu.sqlite',papp/'gpu.sqlite',*(E46/f'{m}_p350_r0.npz' for m in ['ivf','fusion'])]
    (raw/'inputs.json').write_text(json.dumps({str(p):digest(p) for p in paths},indent=2))
    models,mem,scratch=fit(raw,scan,pscan,app,papp)
    input_arch=[dict(np.load(f)) for f in sources]
    for k in ('candidates','answers'):np.testing.assert_array_equal(input_arch[0][k][:N],input_arch[1][k][:N])
    with np.load(app/'verified.npz') as checked:
        for width,source in zip([256,32],input_arch):
            np.testing.assert_array_equal(checked['answer'+str(width)],source['answers'][:N])
    coldq,short=recover(raw,scan,input_arch[0])
    scan_hbm=traffic()
    out=raw/'traces';out.mkdir()
    rows=[]
    for method,archive in zip(['ivf','fusion'],input_arch):
        for b in BATCHES:
            z,info=make(method,b,archive,coldq,short,scan_hbm,models,mem,scratch)
            with (out/f'{method}_b{b}.npz').open('xb') as f:np.savez(f,**z)
            rows.append(info)
            print(method,b,'app_us',round(info['app_us'],2),'host_us',round(info['host_us'],2),'max_w',info['max_w'],'pages/q',info['cold_per_q']+info['raw_per_q'],flush=True)
    table(raw/'overview.csv',rows)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
