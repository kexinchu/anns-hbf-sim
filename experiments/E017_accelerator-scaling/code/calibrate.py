"""Extract kernel busy time inside synchronized NVTX ranges in the two calibrations."""
from pathlib import Path
import csv,json,re,sqlite3,sys
import numpy as np

HERE=Path(__file__).resolve().parents[1]
CFG=json.loads((HERE/'configs/model.json').read_text())
R=CFG['fp32_tflops']/CFG['source_fp32_tflops']
stages='route1 map1 sq1 route2 map2 sq2 cq score'.split()

def write(file,records):
    with Path(file).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)

def sample(folder):
    d=np.load(folder/'cost.npz')['data']
    dev=json.loads((folder/'device.json').read_text())
    assert dev['multiProcessorCount']==24 and dev['memoryBusWidth']==128 and dev['memoryClockRate']==8001000
    assert d[:,18].max()<=7*2**30 and len(d)==62
    con=sqlite3.connect('file:'+str(folder/'gpu.sqlite')+'?mode=ro&immutable=1',uri=True)
    events=con.execute("select text,start,end from NVTX_EVENTS where text like 'p%b%s%.%'").fetchall()
    assert len(events)==462
    by={(int(x[0]),int(x[2]),int(x[3])):x for x in d}
    result=[]
    # Durations are in milliseconds. Copies, CPU work and sync gaps stay fixed.
    for label,t0,t1 in events:
        key,tag=label.split('.')
        rep,b,split=map(int,re.fullmatch(r'p(\d+)b(\d+)s(\d+)',key).groups())
        r=by[rep,b,split]
        kernels=con.execute('''select s.value,k.end-k.start,k.gridX*k.gridY*k.gridZ,k.blockX*k.blockY*k.blockZ
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName
            where k.start>=? and k.end<=? order by k.start''',(t0,t1)).fetchall()
        memset=con.execute('select coalesce(sum(end-start),0) from CUPTI_ACTIVITY_KIND_MEMSET where start>=? and end<=?',(t0,t1)).fetchone()[0]/1e6
        assert kernels,(label,t0,t1)
        cost=project=core=0.
        for name,ns,grid,threads in kernels:
            ms=ns/1e6
            # A small grid can use no more SMs than its CTA count. Keep serial
            # calls at parity, with a one-us per-kernel floor, including fences.
            speed=np.clip((R*24/132)*min(grid,132)/min(grid,24),1,R)
            if name=='ring_doorbell':speed=1
            if name=='indirect_top':
                core+=ms
            else:
                cost+=ms
                project+=min(ms,max(.001,ms/speed))
        if tag in ('score','hot'):assert core>0
        elif tag.startswith('route'):assert any('search_' in k[0] for k in kernels),label
        assert core+cost+memset <= (t1-t0)/1e6+.001
        result.append(dict(profile=folder.parent.name,rep=rep,lo=int(r[1]),b=b,split=split,stage=tag,
            records=int(r[15]),pages=int(r[13]),kernel_count=len(kernels),instrumented_ms=(t1-t0)/1e6,
            other_device_ms=cost+memset,scaled_other_ms=project+memset/R,indirect_ms=core,
            ns_per_record=1e6*core/r[15],kernel_names=','.join(k[0] for k in kernels)))
    con.close()
    return result

def fit(folders,out):
    rows=sum((sample(f) for f in folders),[])
    write(out/'nvtx.csv',rows)
    fit={}
    for b,sp,tag in sorted(set((x['b'],x['split'],x['stage']) for x in rows)):
        sub=[x for x in rows if (x['b'],x['split'],x['stage'])==(b,sp,tag)]
        assert len(sub)==4
        vals={k:float(np.median([x[k] for x in sub])) for k in ('other_device_ms','scaled_other_ms','ns_per_record')}
        fit[b,sp,tag]=dict(b=b,split=sp,stage=tag,**vals)
    write(out/'fit.csv',list(fit.values()))
    for tag in ('score','hot'):
        x=np.array([r['ns_per_record'] for r in rows if r['stage']==tag and r['b']>=16])
        print(tag,'ns per record p05/50/95',np.percentile(x,[5,50,95]),flush=True)
    return fit
if __name__=='__main__':
    fit([HERE/'results'/f'profile-00{i}'/'raw' for i in (1,2)],Path(sys.argv[1]))
