"""Project only the Nsight-confirmed portion of a paired, uninstrumented wall clock."""
import csv,json,sqlite3
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1]
cfg=json.loads((E/'configs/grid.json').read_text())
def read(path):
    with path.open() as file:return list(csv.DictReader(file))
def write(path,rows):
    with path.open('x') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
def project(gpu,prof,out,tag):
    times=read(gpu/'timing.csv')
    assert len(times)==32*len(cfg['modes'])*7
    db=sqlite3.connect('file:'+str(prof/'gpu.sqlite')+'?mode=ro&immutable=1',uri=True)
    windows=db.execute("select text,start,end from NVTX_EVENTS where text like 'sw-%' order by start").fetchall()
    assert len(windows)==128
    recs=[];profile=[];bills={}
    R=cfg['tflops'][1]/cfg['tflops'][0]
    with np.load(gpu/'checks.npz') as c,np.load(prof/'checks.npz') as d:
        assert int(c['peak_bytes'])<7*2**30 and int(d['peak_bytes'])<7*2**30
        fixed=np.load('build/tier30/spann/staged/p35.npz')
        for k in c.files:
            if k!='peak_bytes':assert np.array_equal(c[k],d[k])
        for path in ('full','span'):
            assert np.array_equal(c[path+'_rank'].reshape(-1,35),fixed['selected_heads'])
            assert np.array_equal(c[path+'_active'].reshape(-1,35),fixed['active'])
    for label,start,end in windows:
        _,j,mode=label.split('-');j=int(j)
        assert (j,mode) not in bills
        kernels=db.execute('''select s.value,k.end-k.start,k.gridX*k.gridY*k.gridZ,k.start,k.end
        from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName
        where k.start>=? and k.end<=? order by k.start''',(start,end)).fetchall()
        memset=db.execute('select coalesce(sum(end-start),0) from CUPTI_ACTIVITY_KIND_MEMSET where start>=? and end<=?',(start,end)).fetchone()[0]/1e6
        assert sum('search_' in name for name,*_ in kernels)==1
        if mode!='legacy':assert {'rank_heads','head_scores','pack_meta','submit_range','publish'}<={k[0] for k in kernels}
        if mode=='span':assert any(k[0]=='mask_rows' for k in kernels)
        dev=memset;scaled=dev/R;overlap=0;last=0
        for name,ns,grid,a,b in kernels:
            t=ns/1e6
            speed=np.clip(R*24/132*min(grid,132)/min(grid,24),1.,R)
            if name in ('publish','ring_doorbell'):speed=1
            target=min(t,max(.001,t/speed))
            dev+=t;scaled+=target
            overlap+=max(0,last-a)/1e6;last=max(last,b)
            profile.append(dict(j=j,mode=mode,name=name,grid=grid,ms=t,scaled_ms=target))
        sample=[r for r in times if int(r['j'])==j and r['mode']==mode]
        assert sorted(int(r['trial']) for r in sample)==list(range(7))
        x=[float(r['wall_ms']) for r in sample];wall=np.median(x)
        f=min(1.,wall/dev)
        fixed=wall-f*dev
        cost=fixed+scaled*f
        row=dict(j=j,i=int(sample[0]['i']),mode=mode,wall_ms=wall,p90_ms=np.percentile(x,90),
            nvtx_ms=(end-start)/1e6,dev_ms=dev,scaled_ms=scaled,overlap_ms=overlap,memset_ms=memset,
            clipped=int(f<1.),unscaled_ms=fixed,front_ms=cost)
        assert .1<cost<=wall and 0<=overlap<.1
        recs.append(row);bills[j,mode]=row
    write(out/('calibration'+tag+'.csv'),recs);write(out/('kernels'+tag+'.csv'),profile)
    for mode in cfg['modes']:
        sub=[r for r in recs if r['mode']==mode]
        print(tag,mode,*[round(np.mean([r[k] for r in sub])*1000,2) for k in ('wall_ms','dev_ms','unscaled_ms','front_ms','overlap_ms')],flush=True)
    return bills
