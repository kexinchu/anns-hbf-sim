"""Matched GPU cost deltas on E021. Usage: sim.py OUT gpu-001 main-001 [repeat]."""
import csv,sys,json
from pathlib import Path
from statistics import median
from collections import defaultdict
import numpy as np
from replay import replay
E=Path(__file__).resolve().parents[1]
def exp(n):return next(E.parent.glob('E%03d_*'%n))
def read(file):
    with file.open() as f:return list(csv.DictReader(f))
def write(file,rows):
    with file.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
out=Path(sys.argv[1]);gpu,prior=sys.argv[2:4];repeat='repeat' in sys.argv
cfg=json.loads((E/'configs/grid.json').read_text())
source=E/'results'/gpu/'raw'
assert json.loads((source.parent/'run.json').read_text())['status']=='completed'
truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
frozen=np.load('build/tier30/spann/staged/p35.npz')['answers']
batches=json.loads((exp(20)/'results/owners-001/raw/summary.json').read_text())['batches']
pairs={(int(r['i']),int(r['j'])):r for r in read(E/'analysis/pairs.csv')}
old=exp(21)/'results'/prior/'raw'
route={(int(r['i']),r['mode']):float(r['front_ms']) for r in read(old/'calibration.csv')}
pieces=np.load(exp(18)/'results/sim-001/raw/pieces.npz')['geometric_64_2048']
f,=[r for r in read(exp(18)/'results/sim-001/raw/gpu_fit.csv') if (r['b'],r['mib'])==('64','2048')]
prep_device=float(f['prep_device'])
paths=cfg['paths'];allmodes=cfg['variants']+(['head'] if gpu=='gpu-002' else [])
modes=['base','head'] if repeat else allmodes
z=np.load(source/'answers.npz')
assert z['peak']<=7<<30 and len(z['cases'])==32*len(allmodes)*2
checked=set()
for (i,rep,lo,m,path,hits),ans in zip(z['cases'],z['answers'],strict=True):
    assert batches[rep*16+lo//64]['i']==i and np.array_equal(ans,frozen[rep*1024+lo:rep*1024+lo+64])
    assert (ans[:,:,None]==truth[lo:lo+64,None,:]).any(2).sum()==hits
    checked.add((i,m,path))
assert len(checked)==len(z['cases'])
cmd={}
checks=read(source/'checks.csv')
assert len(checks)==len(z['cases'])*2
for r in checks:
    idx,j,mode=int(r['i']),int(r['j']),r['mode']
    row=pairs[idx,j]
    assert r['scored']==row['pairs' if mode in ('fused','head') else 'records']
    if mode!='base':
        assert all(row[k]==r[k] for k in ('owners_sha','pairs_sha'))
    assert cmd.setdefault((idx,j,r['path']),r['cmd_sha'])==r['cmd_sha']
def aggregate(name,field):
    grouped=defaultdict(list);samples=range(7,14) if repeat else range(7)
    for r in read(source/(name+'.csv')):
        if int(r['trial']) not in samples:continue
        k=int(r['i']),r['mode'],r[field] if field=='path' else int(r[field])
        grouped[k].append(r)
    assert len(grouped)==len(modes)*64
    for k,a in grouped.items():
        assert sorted(int(r['trial']) for r in a)==list(samples)
        if field=='j':
            assert all(int(r['records'])==int(pairs[k[0],k[2]]['pairs' if k[1] in ('head','fused') else 'records']) for r in a)
    return {k:{x:median(float(r[x]) for r in a) for x in a[0] if x.endswith('_ms') or x in ('records','tiles')} for k,a in grouped.items()}
front=aggregate('front','path');score=aggregate('score','j')
R=67/14.56128
def scaled(ms,grid):
    speed=np.clip(R*24/132*min(grid,132)/min(grid,24),1,R)
    return min(ms,max(.001,ms/speed))
def tail(x,n):
    return scaled(x['list_ms'],n)+scaled(x['merge_ms'],64)+x['release_ms']
# Owners and compact lists are double-buffered. The static variant replaces
# the resident 32-bit physical index with one 64-bit record per posting.
extra={'base':0,'fused':2*(32+35)*2**20,'retain':2*(32+35)*2**20,
       'head':82527928*4+2*(35*2**20+111728*8)}
bills=[];deltas=[]
for b in batches:
    i=b['i'];prev=pieces[pieces[:,0]==i]
    assert len(prev)==2 and np.array_equal(prev[:,1],[0,1])
    for path in paths:
        for mode in modes:
            before=front[i,'base',path];after=front[i,mode,path]
            df=after['graph_ms']-before['graph_ms']
            # Retain the original host/device fence residual. Do not deduct
            # more preparation time than the original device portion.
            x,y=score[i,'base',0],score[i,mode,0]
            dp=max(y['prep_ms']-x['prep_ms'],y['prep_ms']-prep_device) if mode!='base' else 0.
            for j,o in enumerate(prev):
                a=score[i,'base',j];z=score[i,mode,j];nr=int(o[11]);n=int(z['records'])
                assert nr==int(a['records'])==int(pairs[i,j]['records'])
                assert o[3]>=prep_device
                dt=tail(z,b['lists'])-tail(a,b['lists'])
                hot=z['hot_ms']/a['hot_ms'];cold=z['cold_ms']/a['cold_ms']
                # Compare hot proxy (cache-resident FP16) and cold real data.
                # Never count more than one credit for changing the score path.
                ratio=max(hot,cold)
                mem=n*1040/1e6
                assert abs(o[8]-max(o[7],nr*1040/1e6/1800))<1e-8
                deltas.append(dict(i=i,j=j,path=path,mode=mode,old_rows=nr,rows=n,old_tiles=a['tiles'],tiles=z['tiles'],
                    graph=after['graph_ms'],base_graph=before['graph_ms'],graph_delta=df,
                    host_wall_delta=after['wall_ms']-before['wall_ms'],prep_delta=dp,tail_delta=dt,
                    prep_device=z['prep_ms'],prep_wall=z['prep_wall_ms'],hot=z['hot_ms'],cold=z['cold_ms'],
                    hot_ratio=hot,cold_ratio=cold,ratio=ratio,old_free=o[7],old_busy=o[8]))
                cases={'base':['control','linear'],'retain':['retain'],
                       'fused':['fused','fixed_busy','roof','no_fee','unscaled','wall'],
                       'head':['head','head_fixed_busy','head_roof','head_unscaled','head_wall']}[mode]
                if repeat:cases=['control'] if mode=='base' else ['head','head_fixed_busy','head_roof']
                for case in cases:
                    front_ms=route[i,path]+df/R
                    prep_ms=o[3]+dp
                    free_ms=max(o[7]*ratio,mem/4800)
                    busy_ms=max(free_ms,mem/1800)
                    cq_ms=o[6];tail_ms=o[9]+dt
                    scored=n
                    if case=='control':
                        free_ms,busy_ms=o[7],o[8]
                    elif case=='linear':
                        # Oracle: no charges for the drop, perfect work scaling.
                        scored=int(pairs[i,j]['pairs'])
                        free_ms=o[7]*scored/nr;busy_ms=o[8]*scored/nr
                    elif case.endswith('fixed_busy'):
                        busy_ms=max(free_ms,o[8])
                    elif case.endswith('roof'):
                        # E017 two-resource interpretation anchored to the
                        # old segmented score, not the absolute speed of this run.
                        oldroof=max(a['hot_ms']/R,a['cold_ms']*256.032/4800,nr*1040/1e6/4800)
                        newroof=max(z['hot_ms']/R,z['cold_ms']*256.032/4800,mem/4800)
                        free_ms=max(o[7]*newroof/oldroof,mem/4800)
                        busy_ms=max(free_ms,mem/1800)
                    elif case=='no_fee':
                        front_ms=route[i,path];prep_ms=o[3];tail_ms=o[9]
                    elif case.endswith('unscaled'):
                        front_ms=route[i,path]+df
                    elif case.endswith('wall'):
                        # Charge any additional non-device wall residual and
                        # replace the preparation delta with a wall-time delta.
                        front_ms+=max(0.,after['wall_ms']-before['wall_ms']-df)
                        prep_ms=max(y['prep_ms'],o[3]+y['prep_wall_ms']-x['prep_wall_ms'])
                    bills.append(dict(case=case,path=path,ref_run=prior,i=i,j=j,front_ms=front_ms,
                        prep_ms=prep_ms,free_ms=free_ms,busy_ms=busy_ms,cq_ms=cq_ms,
                        tail_ms=tail_ms,extra_bytes=extra[mode],scored=scored))
write(out/'deltas.csv',deltas);write(out/'bills.csv',bills)
print('verified cases',len(checked),'slab checks',len(checks),'billing rows',len(bills),flush=True)
replay(out,out/'bills.csv')
