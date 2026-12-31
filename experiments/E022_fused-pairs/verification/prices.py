"""T061. Independently reconstruct E022 per-segment charges from archived measurements."""
from reference import *
from collections import defaultdict
from statistics import median
sys.path.insert(0,str(O/'verification'))
from reprice import project
from ledger import scale
R=67/14.56128
def base():
    hist=P/'E018_streaming-slots/results'
    orig=[r for r in rows(guard(hist/'gpu-001/raw/cost.csv')) if r['nominal']=='64' and r['mib']=='2048' and r['j']=='0']
    assert len(orig)==32
    prep=median(float(r['prep_ms']) for r in orig)
    device=median(float(r['prep_device_ms']) for r in orig)
    assert 0<device<prep
    z=np.load(guard(hist/'sim-001/raw/pieces.npz'))
    charges={(int(x[0]),int(x[1])):x for x in z['geometric_64_2048']}
    assert all(x[3]==prep for x in charges.values())
    return charges,device
def observations(raw,late):
    pool=defaultdict(list)
    for typ,label in [('score','j'),('front','path')]:
        for r in rows(guard(raw/(typ+'.csv'))):
            if (int(r['trial'])>=7)!=late:continue
            k=int(r['i']),r['mode'],r[label]
            pool[k].append(r)
    assert all(len(v)==7 for v in pool.values())
    return {k:{s:median(float(x[s]) for x in obs) for s in obs[0] if s.endswith('_ms') or s=='tiles'} for k,obs in pool.items()}
def close(r,**target):
    for k,v in target.items():
        assert abs(float(r[k])-v)<1.e-9,(r,k,v)
def verify(run):
    folder=E/'results'/run/'raw'
    args=json.loads((folder.parent/'run.json').read_text())['command'].split()
    pos=args.index('sim')+1
    gpu,ref=args[pos:pos+2];late='repeat' in args
    group=E/'results'/gpu/'raw'
    obs=observations(group,late)
    # Independent T057 projection joins the original GPU medians and Nsight kernel windows.
    sample={'main-001':'001','confirm-001':'002'}[ref]
    old=project('gpu-'+sample,'profile-'+sample)
    hist,floor=base()
    directory=np.load(X/'directory.npz')['record_offsets']
    inc_static=4*int(directory[-1])+2*(2240*4096*4+len(directory)*8)
    inc_dynamic=2*(8*1048576*4+2240*4096*4)
    assert inc_static==405299680 and inc_dynamic==140509184,(inc_static,inc_dynamic)
    target={(int(x['i']),int(x['j'])):x for x in rows(V/'reference.csv')}
    deltas=rows(guard(folder/'deltas.csv'))
    aux={(int(r['i']),int(r['j']),r['path'],r['mode']):r for r in deltas}
    assert len(aux)==len(deltas)
    seen=set();origins=set()
    bills=rows(guard(folder/'bills.csv'))
    for b in bills:
        i,j,case,path=int(b['i']),int(b['j']),b['case'],b['path']
        assert b['ref_run']==ref
        assert (i,j,case,path) not in seen
        seen.add((i,j,case,path))
        variant='base' if case in ('control','linear') else 'retain' if case=='retain' else 'head' if case.startswith('head') else 'fused'
        z=aux[i,j,path,variant]
        origins.add((i,j,path,variant))
        r=target[i,j]; before=int(r['records']);unique=int(r['pairs'])
        n=before if case in ('control','retain') else unique
        extra=0 if variant=='base' else inc_static if variant=='head' else inc_dynamic
        k=hist[i,j]
        assert k[11]==before and k[1]==j
        index=int(np.flatnonzero(ix==i)[0])
        cost=old[index,path]['proj']
        oldscore=obs[i,'base',str(j)];newscore=obs[i,variant,str(j)]
        oldpub=obs[i,'base',path];newpub=obs[i,variant,path]
        hot=newscore['hot_ms']/oldscore['hot_ms'];cold=newscore['cold_ms']/oldscore['cold_ms']
        def tail(x):
            return scale(x['list_ms'],int(d[i,14]))+scale(x['merge_ms'],64)+x['release_ms']
        dt=tail(newscore)-tail(oldscore)
        gpufee=newpub['graph_ms']-oldpub['graph_ms']
        wall=newpub['wall_ms']-oldpub['wall_ms']
        prep=k[3] if variant=='base' else k[3]-min(floor,oldscore['prep_ms'])+newscore['prep_ms']
        close(z,old_rows=before,rows=unique if variant in ('head','fused') else before,old_tiles=oldscore['tiles'],
              tiles=newscore['tiles'],graph=newpub['graph_ms'],base_graph=oldpub['graph_ms'],graph_delta=gpufee,
              host_wall_delta=wall,prep_delta=prep-k[3],tail_delta=dt,prep_device=newscore['prep_ms'],
              prep_wall=newscore['prep_wall_ms'],hot=newscore['hot_ms'],cold=newscore['cold_ms'],
              hot_ratio=hot,cold_ratio=cold,ratio=max(hot,cold),old_free=k[7],old_busy=k[8])
        pub=cost+gpufee/R
        tail_bill=k[9]+dt
        if case=='no_fee':pub,prep,tail_bill=cost,k[3],k[9]
        if case.endswith('wall'):
            pub+=max(wall-gpufee,0.)
            prep=max(newscore['prep_ms'],k[3]+newscore['prep_wall_ms']-oldscore['prep_wall_ms'])
        if case.endswith('unscaled'):pub=cost+gpufee
        multiplier=max(hot,cold)
        if case.endswith('roof'):
            def roof(x,count):return max(x['hot_ms']/R,x['cold_ms']*256.032/4800,count*1040/4.8e9)
            multiplier=roof(newscore,n)/roof(oldscore,before)
        free=max(multiplier*k[7],n*1040/4.8e9)
        busy=max(free,n*1040/1.8e9)
        if case=='linear':free,busy=k[7]*n/before,k[8]*n/before
        if case.endswith('fixed_busy'):busy=max(free,k[8])
        close(b,front_ms=pub,prep_ms=prep,free_ms=free,busy_ms=busy,cq_ms=k[6],tail_ms=tail_bill,
              extra_bytes=extra,scored=n)
    assert set(aux)==origins
    print('PASS',run,'charged segments',len(bills),'GPU comparisons',len(aux),'archived residual us',round((k[3]-floor)*1000,3),flush=True)
if __name__=='__main__':
    for run in sys.argv[1:]:verify(run)
