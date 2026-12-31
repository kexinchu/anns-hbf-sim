"""Paired serial-leader control timing; state snapshots from the real base replay."""
import sys
from statistics import median,fmean
import numpy as np
import cupy as cp
from common import *
def main(out):
    kernel=cp.RawModule(code=(E/'code/price.cu').read_text(),options=('-std=c++17',))
    names=['control','phase','guard'];fn={n:kernel.get_function(n) for n in names}
    for f in fn.values():f.compile()
    stream=cp.cuda.Stream.null
    mark=cp.empty(2,'u8');buf=cp.empty(1024,'u8')
    logs=[];result=[];files={}
    for r in range(2):
        run=E/'results/control-001'
        summary=json.loads(pinned(run,f'base/r{r}/receipt.json').read_text())
        root=BIG/'control-001'/f'base/r{r}'
        def signed(file):
            p=root/file;assert sha(p)==summary['outputs'][str(p)]
            files[str(p)]=sha(p);return rows(p)
        stage={x['seq']:x['phase'] for x in signed('phase.csv')}
        groups=signed('groups.csv');bells=signed('decisions.csv')
        for g in groups:
            epoch=int(g['epoch']);lo=int(g['offset']);hi=lo+int(g['pages'])
            q=[a for a in bells if lo<=int(a['ordinal'])<hi]
            assert sum(int(a['count']) for a in q)==hi-lo
            state=np.array([[int(stage[a['seq']]=='score'),int(a['completed']),int(a['need']),int(a['count'])] for a in q],dtype=np.uint32)
            arrival=np.array([int(a['tick']) for a in q],dtype=np.uint64)
            x=cp.asarray(state);y=cp.asarray(arrival)
            n=len(state);expected={}
            for name in names:
                prev=0;v=[]
                for tick,(s,got,total,count) in zip(arrival,state):
                    slow=(name=='phase' and s) or (name=='guard' and s and total and 100*int(got)>=75*int(total))
                    prev=max(int(tick),prev)+int(count)*(7200 if slow else 3000);v.append(prev)
                expected[name]=np.asarray(v,dtype='u8')
            paired=[]
            for t in range(-2,9):
                row=dict(rep=r,epoch=epoch,trial=t,bells=n);order=(t+epoch+r)%3
                for name in names[order:]+names[:order]:
                    fn[name]((1,),(32,),(x,y,buf,mark,np.int32(n)))
                    stream.synchronize()
                    a,b=map(int,mark.get());assert b>a
                    if t in (-2,8):np.testing.assert_array_equal(buf[:n].get(),expected[name])
                    row[name+'_ns']=b-a
                logs.append(row)
                if t>=0:paired.append(row)
            d=dict(rep=r,epoch=epoch,bells=n)
            for name in names[1:]:
                delta=median(x[name+'_ns']-x['control_ns'] for x in paired)
                d[name+'_raw_ns']=delta;d[name+'_us']=max(0,delta)/1000
            result.append(d)
    save(out/'trials.csv',logs);save(out/'paired.csv',result)
    put(out/'inputs.json',files)
    f,t=cp.cuda.runtime.memGetInfo();assert t-f<7*2**30
    check=dict(used_bytes=t-f,cupy=cp.__version__,groups=len(result))
    for key in ('phase_us','guard_us'):
        check[key]=fmean(d[key] for d in result)
    put(out/'stats.json',check);print(check)
if __name__=='__main__':main(Path(sys.argv[1]))
