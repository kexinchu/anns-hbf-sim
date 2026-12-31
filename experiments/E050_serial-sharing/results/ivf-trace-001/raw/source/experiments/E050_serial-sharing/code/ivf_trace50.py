"""Owner-tag aware IVF planner charges. Reuse calibrated non-planner E047 work once."""
from ivf_plan50 import ROOT, P, SIZES, LEVELS, HOT, RAW, ARCH, N, PRICES, table
import sys, csv, json, hashlib
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
from ivf_trace import profile, digest, DATA
import numpy as np
X=Path(__file__).resolve().parents[1]
source={}
def read(path):
    path=Path(path)
    rel=str(path.resolve().relative_to(ROOT))
    source[rel]=digest(path)
    run=next((d for d in path.parents if (d/'run.json').exists()),None)
    if run and path.is_relative_to(run/'raw'):
        m=meta(run)
        assert m['status']=='completed' and m['raw_sha256'][rel]==source[rel],path
    return path
@lru_cache(None)
def meta(run):
    return json.loads((run/'run.json').read_text())
def old_trials():
    rows=csv.DictReader(read(ROOT/'experiments/E049_original-serial/analysis/grid.csv').open())
    return {(r['method'],int(r['B'])):r for r in rows if r['method'] in ('ivf','fusion')}
def old_costs():
    old={}
    for run in ['ivf-trace-001','ivf-edge-002']:
        f=read(P/f'results/{run}/raw/calibration.csv')
        for r in csv.DictReader(f.open()):
            key=int(r['B']),r['stage']
            assert key not in old
            old[key]=np.array([float(r['target_us']),float(r['host_us'])])
    return old

def calibrate(raw,src):
    plain,device=defaultdict(list),defaultdict(list)
    for r in csv.DictReader(read(src/'plain/samples.csv').open()):
        plain[int(r['B']),r['stage']].append(float(r['wall_us']))
    ranges=profile(read(src/'profile/gpu.sqlite'))
    table(raw/'ranges.csv',ranges)
    for r in ranges:
        assert r['names'].startswith('make_keys,') and r['names'].endswith(',bind_keys') and ',heads,' in r['names']
        device[r['b'],r['stage']].append([r['other_us'],r['scaled_other_us']])
    assert set(plain)==set(device)
    model={};summary=[]
    for (b,tag),wall in sorted(plain.items()):
        assert len(wall)==3*len(device[b,tag])
        level,name=tag.split('_')
        w0=np.median(wall)
        u,v=np.median(device[b,tag],axis=0)
        h=max(w0-u,0)
        t=h+v*min(1.,w0/u)
        # A single query has exactly one directory, whatever the owner policy.
        if b==1:
            w0=np.median(plain[1,'L0_'+name]+plain[1,'L1_'+name])
            u,v=np.median(device[1,'L0_'+name]+device[1,'L1_'+name],axis=0)
            h=max(w0-u,0);t=h+v*min(1.,w0/u)
        model[level,b,name]=np.array([t,h])
        summary.append(dict(level=level,B=b,stage=name,unpooled_wall_median_us=np.median(wall),
            wall_p25_us=np.percentile(wall,25),wall_p75_us=np.percentile(wall,75),wall_median_us=w0,
            n_plain=len(wall),n_profile=len(device[b,tag]),device_us=u,scaled_device_us=v,host_us=h,target_us=t))
    table(raw/'planner.csv',summary)
    return model

def cold_checks(raw,src):
    a=dict(np.load(read(ARCH/'30m.p350.w256.n1024.npz')))
    c=a['candidates'][:N]
    short=np.load(read(P/'results/ivf-scan-002/raw/short.npy'))
    single=dict(np.load(read(src/'check/logical/ivf_b1_L0.npz')))
    cold=[];bounds=[]
    for q in range(1024):
        page=single['pages'][single['cuts'][q*2]:single['cuts'][q*2+1]].astype('i8')-RAW
        assert np.setdiff1d(c[q][c[q]>=HOT]//8,page).size==0
        cold.append(page)
        if q not in (450,471,639,952):np.testing.assert_array_equal(page,np.unique(short[q][short[q]>=HOT]//8))
    for i in range(256):
        union=a['pages'][a['offsets'][3*i]:a['offsets'][3*i+1]].astype('i8')-RAW
        np.testing.assert_array_equal(np.unique(np.concatenate(cold[4*i:4*i+4])),union)
        for q in range(4*i,4*i+4):
            if q not in (450,471,639,952): continue
            others=np.concatenate([cold[j] for j in range(4*i,4*i+4) if j!=q])
            certain=np.union1d(np.setdiff1d(union,others),c[q][c[q]>=HOT]//8)
            np.testing.assert_array_equal(certain,cold[q])
            upper=min(len(union),512-int((c[q]<HOT).sum()))
            bounds.append(dict(query=q,known_pages=len(certain),upper_pages=upper,max_extra=upper-len(certain)))
    assert sum(r['max_extra'] for r in bounds)==84
    table(raw/'ambiguity.csv',bounds)
    return c,a['answers'][:N],sum(map(len,cold))

def main(raw,rid):
    src=X/'results'/rid/'raw'
    model=calibrate(raw,src);old=old_costs();trials=old_trials()
    cands,answer,coldn=cold_checks(raw,src)
    gt=np.load(read(DATA/'30m.gt.npy'),mmap_mode='r')[256:1280,:10]
    hits=(answer[:,:,None]==gt[:,None,:]).any(2).sum(1)
    assert hits.sum()==9758
    data=raw/'traces';data.mkdir()
    summary=[]
    for (m,b),ancestor in sorted(trials.items()):
        width,stop=(256,256) if m=='ivf' else (32,96)
        stages=['cold']+[f'plan{width}r{j}' for j in range(stop//width)]
        nr=len(stages)
        stem=f'{m}_b{b}'
        h=json.loads(read(P/'results'/ancestor['parent_run']/'raw'/(stem+'.json')).read_text())
        z=dict(np.load(read(ROOT/h['source'])))
        assert h['source_sha']==digest(ROOT/h['source'])
        assert np.array_equal(z['answers'],answer) and np.array_equal(z['hits'],hits)
        assert np.all(z['overlap_us']==0) and (answer[:,:,None]==cands[:,None,:stop]).any(2).all()
        sizes=np.diff(np.r_[np.arange(0,N,b),N]);nb=len(sizes)
        assert np.array_equal(z['batch'],np.repeat(np.arange(nb),nr))
        assert len(z['pre_us'])==len(z['post_us'])==nr*nb
        assert np.array_equal(z['useful_bytes'],[len(np.unique(cands[s:s+b,:stop]))*1024 for s in range(0,N,b)])
        for level in LEVELS:
            check=dict(np.load(read(src/f'check/logical/{stem}_{level}.npz')))
            pages=check['pages'];cuts=check['cuts']
            lengths=np.diff(cuts).reshape(nb,nr)
            assert (lengths>0).all() and len(pages)==cuts[-1]
            cold,full=int(lengths[:,0].sum()),int(lengths[:,1:].sum())
            if level=='L1':
                np.testing.assert_array_equal(pages,z['pages']);np.testing.assert_array_equal(cuts,z['cuts'])
            else:
                assert cold==coldn
                assert full==sum(len(np.unique(v//4)) for v in cands[:,:stop])
                assert np.all(lengths[:,0]>=np.diff(z['cuts']).reshape(nb,nr)[:,0])
                assert np.all(lengths[:,1:].sum(1)>=np.diff(z['cuts']).reshape(nb,nr)[:,1:].sum(1))
            landing=int(max(lengths[:,0].max(),lengths[:,1:].sum(1).max()))
            private=int(z['private_bytes'])+(landing-int(z['landing_pages']))*4096+8*512*b
            shared=int(z['shared_bytes'])
            # Price each real tail at its own width. A full planner has an
            # independent memory floor; the original short scan is charged once.
            newpre=[];planner=[];removed=[]
            for j,n in enumerate(sizes):
                k=min(n,256)
                for phase,name in enumerate(stages):
                    idx=j*nr+phase
                    oldplan=old[k,name]*(n//k)
                    remaining=np.array([z['pre_us'][idx],z['pre_host_us'][idx]])-oldplan
                    assert remaining.min()>-1e-7
                    if phase==0:
                        sb=n if n<=128 else 64
                        np.testing.assert_allclose(remaining,old[sb,'short']*(n//sb),rtol=1e-10)
                        base=max(remaining[0],remaining[1]+z['pre_bytes'][idx]/4.8e6)
                    else:
                        assert np.abs(remaining).max()<1e-7
                        base=0.
                    t,hhost=model[level,k,name]*(n//k)
                    slots=n*(512 if phase==0 else width)
                    charge=max(t,hhost+(72*slots)/4.8e6)
                    planner.append(charge);removed.append(oldplan[0]);newpre.append(base+charge)
            post=np.maximum(z['post_us'],z['post_host_us']+z['post_bytes']/4.8e6)
            words=dict(method=m,level=level,B=b,recall=hits.sum()/(N*10),pages=pages,cuts=cuts,
                batch=z['batch'],useful_bytes=z['useful_bytes'],shared_bytes=shared,private_bytes=private,
                pre_us=np.array(newpre),post_us=post,planner_us=np.array(planner),old_plan_us=np.array(removed),
                answers=answer,hits=hits,landing_pages=landing,directory_bytes=8*512*b)
            name=stem+'_'+level
            with (data/(name+'.npz')).open('xb') as f:np.savez(f,**words)
            summary.append(dict(name=name,level=level,B=b,method=m,archive=h['source'],header=ancestor['parent_run'],
                cold=cold,full=full,pages=cold+full,landing=landing,shared=shared,private=private,directory=8*512*b,
                max_vram=shared+private+int(lengths.max())*32,batches=nb,rounds_batch=nr,
                old_plan_us_batch=sum(removed)/nb,plan_us_batch=sum(planner)/nb,app_us_batch=(sum(newpre)+post.sum())/nb,
                query_mean_app_ms=(np.array(newpre)+post).reshape(nb,nr).sum(1).dot(sizes)/N/1000))
            print(name,cold,full,round(sum(planner)/nb,3),round((sum(newpre)+post.sum())/nb,3),flush=True)
    assert len(summary)==56
    table(raw/'overview.csv',summary)
    read(P/'code/ivf_trace.py')
    (raw/'inputs.json').write_text(json.dumps(source,indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
