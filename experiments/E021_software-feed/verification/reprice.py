"""Reconstruct projected prices by joining noninstrumented samples and GPU kernels."""
import sqlite3
from ledger import *
from gpu_check import MODES
@lru_cache(maxsize=None)
def profile(folder):
    raw=E/'results'/folder/'raw'
    db=guard(raw/'gpu.sqlite')
    q=sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)
    ranges=q.execute("select text,start,end from NVTX_EVENTS where text like 'sw-%'").fetchall()
    assert len(ranges)==128
    # Reproduce E017 summed durations. Separately bound overlapping CUPTI charges.
    result={}
    for tag,a,b in ranges:
        sw,j,mode=tag.split('-')
        kernels=q.execute("""select k.start,k.end,k.gridX*k.gridY*k.gridZ,n.value
          from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds n on n.id=k.shortName
          where k.start>=? and k.end<=?""",(a,b)).fetchall()
        zero=q.execute("""select start,end from CUPTI_ACTIVITY_KIND_MEMSET where start>=? and end<=?""",(a,b)).fetchall()
        spans=sorted(zero+[(t,u) for t,u,g,name in kernels])
        assert all(t<u for t,u in spans)
        overlap=sum(max(t-u,0) for (_,t),(u,_) in zip(spans,spans[1:]))/1.e6
        assert overlap<.004
        names=[k[3] for k in kernels]
        assert names.count('search_single_cta')==names.count('head_scores')==1
        assert names.count('mask_rows')==int(mode=='span')
        assert names.count('rank_heads')==names.count('publish')==int(mode!='legacy')
        assert names.count('ring_doorbell')==int(mode=='legacy')
        device=sum(u-t for t,u in spans)/1.e6
        dst=sum((u-t)/1.e6/R for t,u in zero)
        cagra=0
        for t,u,g,name in kernels:
            ms=(u-t)/1.e6
            adj=ms if name in ('publish','ring_doorbell') else scale(ms,g)
            dst+=adj
            if name=='search_single_cta':cagra=adj
        assert cagra>0
        result[int(j),mode]=device,dst,cagra,overlap
    q.close()
    assert len(result)==128
    return result
@lru_cache(maxsize=None)
def project(gpu='gpu-001',nsys='profile-001'):
    dev=profile(nsys)
    data=defaultdict(list)
    for row in rows(guard(E/'results'/gpu/'raw/timing.csv')):
        key=int(row['j']),row['mode']
        data[key].append(float(row['wall_ms']))
    fees={}
    for key,walls in data.items():
        a,b,c,o=dev[key]
        w=median(walls)
        h=max(0.,w-a)
        fees[key]=dict(wall=w,source=a,host=h,device=b*min(1.,w/a),proj=h+b*min(1.,w/a),
            clipped=int(w<a),cagra=c*min(1.,w/a),overlap=o)
    return fees
if __name__=='__main__':
    res=project(*sys.argv[1:])
    for k in MODES:
        sample=[res[j,k] for j in range(32)]
        print(k,', '.join('%s %.6f'%(field,np.mean([z[field] for z in sample])) for field in sample[0]))
