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
    scratch={m['b']:max(0,m['resident']-m['landing']-calib['start']) for m in calib['monitor']}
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
