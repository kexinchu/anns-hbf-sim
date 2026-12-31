"""Validation and projection of measured CUDA stages. No score tariff is free."""
import csv,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
E=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(E.parent/'E018_streaming-slots/code'))
from cost import scale,write,R

def fit_gpu(gpu,batches,out,cfg):
    ans=np.load(gpu/'answers.npz')
    cases=ans['cases'];ids=ans['answers']
    assert int(ans['peak'])<=7*2**30 and len(ids)==len(cases)*64
    p35=np.load('build/tier30/spann/staged/p35.npz')['answers']
    truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    done=set()
    for g,(i,rep,lo,s,j,hits) in enumerate(cases):
        r=batches[i]
        assert (rep,lo,hits)==(r['rep'],r['lo'],r['hits']) and (i,s,j) not in done
        done.add((i,s,j))
        a=ids[64*g:64*(g+1)]
        assert np.array_equal(a,p35[rep*1024+lo:rep*1024+lo+64])
        assert (a[:,:,None]==truth[lo:lo+64,None,:]).any(-1).sum()==hits
    expected={(i,s,j) for i in batches for s in cfg['shards'] for j in range(cfg['gpu_repeat'])}
    assert done==expected|{(i,0,0) for i in batches}
    samples=defaultdict(list);seen=set()
    for x in csv.DictReader((gpu/'cost.csv').open()):
        row={k:(float(v) if k.endswith('_ms') else int(v)) for k,v in x.items()}
        i,s,j=row['i'],row['shards'],row['j'];r=batches[i]
        assert (i,s,j) not in seen and row['pages']==r['n']
        assert all(r[k]==row[k] for k in ('pairs','records','distinct','lists','rep','lo'))
        assert all(0<v<1000 for k,v in row.items() if k.endswith('_ms'))
        seen.add((i,s,j));samples[i,s].append(row)
    assert seen==expected
    options=[];fit={};per_batch=[]
    for s in cfg['shards']:
        bills=[]
        for i,r in batches.items():
            def med(k,common=False):
                sizes=cfg['shards'] if common else [s]
                return float(np.median([t[k+'_ms'] for size in sizes for t in samples[i,size]]))
            mask=med('zero_mask',True)/R+scale(med('mask',True),r['lists'])
            owner=med('zero_owner',True)/R+scale(med('owners',True),r['lists'])+scale(med('emit',True),(r['n']+255)//256)
            reset=med('reset')/R
            merge=scale(med('merge'),64);fence=med('fence')
            hot=med('hot')/R
            # Matched HBM path uses at least one read per distinct vector.
            mb=r['distinct']*1024/1e6
            read=max(med('cold')*256.032,mb)
            bill=dict(i=i,shards=s,mask_ms=mask,owner_ms=owner,reset_ms=reset,merge_ms=merge,fence_ms=fence,
                      hot_ms=hot,cold_mb=read,source_cold_ms=med('cold'),source_hot_ms=med('hot'))
            bills.append(bill);fit[i,s]=bill
        options.append(dict(shards=s,**{k:np.mean([x[k] for x in bills]) for k in bills[0] if k not in ('i','shards')}))
        per_batch.extend(bills)
    for r in options:r['score_reset_tail_ms']=sum(r[k] for k in ('hot_ms','reset_ms','merge_ms','fence_ms'))
    chosen=min(options,key=lambda x:x['score_reset_tail_ms'])['shards']
    write(out/'gpu_fit.csv',per_batch);write(out/'tariffs.csv',options)
    print('verified ordered answers',len(ids),'chosen shards',chosen,'peak bytes',int(ans['peak']),flush=True)
    return {i:fit[i,chosen] for i in batches},chosen

def base_service(d,ids,p):
    fit={x['stage']:x for x in csv.DictReader((E.parent/'E017_accelerator-scaling/results/ticks-001/raw/fit.csv').open()) if x['b']=='64' and x['split']=='0'}
    def device(i,key,index):
        a=fit[key];v=float(a['other_device_ms']);t=float(a['scaled_other_ms'])
        if key=='score':v+=d[i,15]*float(a['ns_per_record'])/1e6
        return t*min(1.,d[i,index]/max(v,1.e-12))
    result={}
    for i in ids.ravel():
        f=sum(device(i,k,j) for k,j in [('route1',4),('map1',5),('sq1',6)])
        t=device(i,'cq',10)+device(i,'score',11)
        assert abs(f+t-p[i,6])<1.e-8 and f<=p[i,0]+1e-9 and t<=p[i,2]+1e-9
        result[i]=(f,t)
    return result
