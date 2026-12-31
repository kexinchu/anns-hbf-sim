"""Supplementary CUPTI accounting, distinct from the complete direct event runs."""
from list_common import *
import csv,sqlite3
from collections import defaultdict
def table(p,rows):
    with p.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def observed(path):
    db=sqlite3.connect(f'file:{path}/gpu.sqlite?mode=ro&immutable=1',uri=True)
    labels=dict(json.loads((path/'tags.json').read_text()))
    windows=db.execute("select text,start,end from NVTX_EVENTS where text like 'list.%'").fetchall()
    assert len(windows)==len(labels)
    kernels=db.execute('select k.start,k.end,s.value,k.gridX*k.gridY*k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start').fetchall()
    starts=np.array([r[0] for r in kernels]);rows=[]
    ms=db.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMSET order by start").fetchall() if db.execute("select count(*) from sqlite_master where name='CUPTI_ACTIVITY_KIND_MEMSET'").fetchone()[0] else []
    mt=np.array([r[0] for r in ms])
    for tag,t0,t1 in windows:
        _,method,B,stage,j=tag.split('.')
        ss=kernels[np.searchsorted(starts,t0):np.searchsorted(starts,t1)]
        assert len(ss)>0 and max(s[1] for s in ss)<=t1
        if stage=='dist':
            assert ss[-1][2]=='tile_top'
            ss=ss[-1:];stage='hot'
        raw=scaled=core=0.
        for start,end,name,grid in ss:
            us=(end-start)/1e3
            if name in ('tile_top','score'):core+=us
            else:raw+=us;scaled+=float(scale(us,grid))
        for start,end in ms[np.searchsorted(mt,t0):np.searchsorted(mt,t1)]:
            us=(end-start)/1e3;raw+=us;scaled+=us/R
        rows.append(dict(method=method,B=int(B),stage=stage,j=int(j),work=labels[tag],other_us=raw,scaled_us=scaled,core_us=core,kernels=len(ss),names=','.join(r[2] for r in ss)))
    db.close();return rows
def fit(out,m,B,fil,rows):
    with np.load(fil) as f:z=dict(f)
    sp=m=='spann';w=z['scored_n'];rt=z['route' if sp else 'plan'];sc=z['scores' if sp else 'elapsed']
    def med(tag,key,per=False):
        return np.median([r[key]/(r['work'] if per else 1) for r in rows if r['stage']==tag])
    # Uniform independent per-stage medians from actual CUPTI samples. Normalize
    # distance by rows, preserving each batch's measured uninstrumented wall.
    r0=med('route','other_us');r1=med('route','scaled_us')
    o0=med('score','other_us');o1=med('score','scaled_us')
    c0=med('score','core_us',True);h0=med('hot','core_us',True)
    assert min(r0,r1,o0,o1,c0,h0)>0
    # Per-event ratios retain changes in actual query mix, terminal groups and
    # short batches. The central value is determined by synchronized CUPTI.
    route=rt[:,1:].sum(1)
    factor=r0/np.median(route);device=route*factor
    ph=np.maximum(0,rt[:,0]-device)
    first=ph+np.minimum(rt[:,0],device)*(r1/r0)
    c=sc[:,1]*c0/np.median(sc[:,1]/w)
    other=sc[:,2:-1].sum(1);other=other*o0/np.median(other)
    hot=sc[:,-1]*h0/np.median(sc[:,-1]/w)
    scf=np.minimum(1.,sc[:,0]/np.maximum(c+other,1e-12))
    host=np.maximum(0,sc[:,0]-c-other)
    scan=host+scf*other*o1/o0+distance(scf*c,scf*hot,w)
    if sp:merge=mhost=np.zeros(len(rt))
    else:
        pp=z['final'];mhost=np.maximum(0,pp[:,0]-pp[:,1]);merge=mhost+scale(np.minimum(pp[:,0],pp[:,1]),B)
    summ=lambda a,sfx:float(sum(a[key+sfx].sum() for key in ('pre','overlap','post'))/1e3)
    lay=E/'results/lists-boundary-001/raw/layout'/f'{m}_b{B}.npz'
    input_layout=dict(np.load(lay)) if lay.exists() else (dict(np.load(E/'results/lists-extra-001/raw/layout'/f'{m}_b{B}.npz')) if m=='rummy' and B==2 else source(m,B))
    t=budget(input_layout,first,ph,scan,host,merge,mhost,int(z['shared_bytes']),int(z['private_bytes']),
             reference=sha(fil),profiled=True,answers=z['answers'])
    with (out/f'traces/{m}_b{B}.npz').open('xb') as h:np.savez(h,**t)
    return dict(method=m,B=B,n=len(rows),event_ms=summ(z,'_us'),nsys_ms=summ(t,'_us'),
        event_host_ms=summ(z,'_host_us'),nsys_host_ms=summ(t,'_host_us'),
        route_profile_device_us=r0,route_event_us=float(np.median(route)),route_factor=factor,
        score_profile_ns_per_row=c0*1e3,score_event_ns_per_row=float(np.median(sc[:,1]/w)*1e3),
        hot_profile_ns_per_row=h0*1e3,hot_event_ns_per_row=float(np.median(sc[:,-1]/w)*1e3),
        other_profile_us=o0,other_event_us=float(np.median(sc[:,2:-1].sum(1))),
        profile_cost_change_pct=(summ(t,'_us')/summ(z,'_us')-1)*100)
if __name__=='__main__':
    out=Path(sys.argv[1]);(out/'traces').mkdir()
    sample=observed(E/'results'/sys.argv[2]/'raw');table(out/'samples.csv',sample)
    groups=defaultdict(list)
    for r in sample:groups[r['method'],r['B']].append(r)
    summary=[]
    for (method,B),rows in sorted(groups.items()):
        edge=method=='spann' and B in {72,80,84,85,88,112,144,160}
        if len(sys.argv)>3 and ((sys.argv[3]=='base' and edge) or (sys.argv[3]=='edge' and not edge)):continue
        raw=E/f'results/lists-{method}-001/raw/traces/{method}_b{B}.npz'
        if not raw.exists():raw=E/('results/lists-boundary-cal-001/raw/traces' if method=='spann' else 'results/lists-extra-cal-001/raw/traces')/f'{method}_b{B}.npz'
        summary.append(fit(out,method,B,raw,rows))
    table(out/'summary.csv',summary)
