"""Check extra decision logic against measured online caps, independent of host time."""
import numpy as np, cupy as cp
from statistics import median
from common import *
import sys

def main(out,run,case):
    paths=[E/'cal/load.md',E/'cal/load.cu']
    root=E/'results'/run
    cfg=pinned(root,case+'/config.json');paths.append(cfg)
    cnf=json.loads(cfg.read_text()); assert cnf['mode']=='load50'
    lo,hi,lead=(int(cnf[k]) for k in ('low','high','lead'))
    module=cp.RawModule(code=paths[1].read_text(),options=('-std=c++17',))
    names=['fixed','phase','water','load50']
    f={k:module.get_function(k) for k in names}
    for v in f.values():v.compile()
    samples=[];snapshots=[];deltas=[];tags=['front','wait','pre']
    for r in range(2):
        paths.extend(pinned(root,f'{case}/r{r}/{t}.csv') for t in ('groups','caps','phase'))
        g,cs,ps=map(rows,paths[-3:])
        assert len(g)==713
        history=[(0,0)]+[(int(a['overlap']),int(a['done'])-int(a['core'])) for a in g[:-1]]
        prev=cp.asarray(np.asarray(history,dtype='u8'))
        vs=[]; gold=[]
        for p,c in zip(ps,cs,strict=True):
            assert p['seq']==c['seq'] and p['begin']==c['tick']
            if p['phase'] not in tags: continue
            s=tags.index(p['phase']);i=int(c['consumed'])
            ready=(s==1 and int(g[i]['ready'])<=int(c['tick'])) or (s==2 and int(c['ready'])>0)
            if i and s==2:assert int(g[i-1]['done'])<=int(c['tick'])
            vs.append((s,int(ready),i,len(g)))
            gold.append((int(c['cap']),int(c['frontier'])))
            snapshots.append(dict(rep=r,seq=p['seq'],phase=s,ready=int(ready),consumed=i,prev_rx=history[i][0],prev_core=history[i][1],cap=c['cap'],end=c['frontier']))
        assert len(vs)==16+2*len(g)
        expected={}
        for name in names:
            cap=lead;xs=[]
            for s,ready,i,n in vs:
                if name=='fixed':cap=lo
                elif s==0:cap=lead
                elif s==1 and not ready:cap=min(8,lead)
                elif s==2 and name=='load50':
                    done,span=history[i]
                    cap=lo if ready and span and 2*done>=span else hi
                elif s==2:cap=hi if name=='water' and not ready else lo
                xs.append((cap,min(i+cap,n)))
            expected[name]=np.asarray(xs,dtype='u4')
        np.testing.assert_array_equal(gold,expected['load50'])
        dev=cp.asarray(np.array(vs,dtype='u4'));ans=cp.empty((len(vs),2),'u4');times=cp.empty(2,'u8')
        obs=[]
        for j in range(-2,11):
            a={'rep':r,'trial':j,'groups':len(g),'decisions':len(vs)}
            rotate=(j+r)%len(names)
            for name in names[rotate:]+names[:rotate]:
                f[name]((1,),(32,),(dev,prev,ans,times,np.int32(len(vs)),np.uint32(lo),np.uint32(hi),np.uint32(lead)))
                cp.cuda.Stream.null.synchronize()
                start,stop=map(int,times.get());assert stop>start
                a[name+'_ns']=stop-start
                np.testing.assert_array_equal(ans.get(),expected[name])
            if j>=0:obs.append(a)
            samples.append(a)
        for name in names[1:]:
            d=median(x[name+'_ns']-x['fixed_ns'] for x in obs)
            deltas.append(dict(rep=r,name=name,case=case,lo=lo,hi=hi,lead=lead,delta_ns=d,ns_per_group=d/len(g)))
    save(out/'paired.csv',deltas);save(out/'snapshots.csv',snapshots);save(out/'trials.csv',samples)
    put(out/'inputs.json',{rel(p):sha(p) for p in paths})
    free,total=cp.cuda.runtime.memGetInfo();assert total-free<7*2**30
    put(out/'stats.json',dict(used_bytes=total-free,decisions=len(snapshots),cupy=cp.__version__))
    print(deltas)
if __name__=='__main__':main(Path(sys.argv[1]),*sys.argv[2:])
