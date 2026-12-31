"""Independent checks for all frozen-traffic runs. Representative points also replay every page."""
from schedule import *
from reprice import project,MODES
@lru_cache(maxsize=2)
def freeze(sample):
    gp=f'gpu-{sample:03}';pr=f'profile-{sample:03}'
    source=project(gp,pr)
    timings=rows(E/'results'/gp/'raw/timing.csv')
    for j,k in source:
        x=np.array([float(r['wall_ms']) for r in timings if int(r['j'])==j and r['mode']==k])
        source[j,k]['p90']=np.percentile(x,90)
    return source
def verify_calibration(folder):
    raw=E/'results'/folder/'raw'
    desc=json.loads((raw.parent/'run.json').read_text())
    sample=int(desc['command'].split(' gpu-')[1].split()[0])
    assert f'profile-{sample:03}' in desc['command']
    z=freeze(sample);prices=rows(raw/'calibration.csv')
    assert len(prices)==128
    assert set((int(r['j']),r['mode']) for r in prices)==set(z)
    for x in prices:
        j=int(x['j']);k=x['mode']
        v=z[j,k]
        assert int(x['i'])==labels[j] and int(x['clipped'])==v['clipped']
        for target,ref in [('wall_ms','wall'),('p90_ms','p90'),('dev_ms','source'),('unscaled_ms','host'),('front_ms','proj')]:
            assert abs(float(x[target])-v[ref])<1.e-9,(j,k,target)
        assert 0<=float(x['overlap_ms'])<.004
        assert abs(float(x['scaled_ms'])*min(1.,v['wall']/v['source'])-v['device'])<1.e-9
    print('PASS',folder,'128 independently projected front charges',flush=True)
    return z
def check_front(r,bills):
    g=int(r['grain_mib']);k=r['path'];route=r['route'];fee=float(r['fee_us'])
    _,old_p=old()
    if route=='old':
        prior=np.load(E20/'timeline.npz')[k+'_main_0_0_0_1_inputs']
        # E020 staged meta for the same width includes the graph-independent
        # 2-GiB prep and the 10 us scheduler charge. Restore the pre-prep front.
        y=prior[:,4]-prior[:,7]-.010
        np.testing.assert_allclose(y,old_p[labels,0]+prior[:,8])
    else:
        mode={'paired':'legacy','livecost':'live'}.get(route,k)
        v=[bills[j,mode] for j in range(32)]
        y=np.array([a['proj'] for a in v])
        if route=='wall':y=np.array([a['wall'] for a in v])
        elif route=='tail90':y+=np.array([a['p90']-a['wall'] for a in v])
        else:assert route in ('graph','paired','livecost')
    return y+fee/1000.
def budget(r):
    w=int(r['w']);g=int(r['grain_mib']);c=int(r['groups']);m=2**20
    assert g*c==int(r['pool_mib'])
    z=np.load(E16/'trace.npz')
    resident=int(d[:,18].max())-int(z['fixed_buffers'].sum())
    peak=int(d[labels,13].max())
    all_bytes=resident+g*c*m+(w-1)*(30000000+28*peak+4*m)+(12*w+8)*m
    if r['route']!='old':
        all_bytes+=8*m+w*(30000000+28*(2**20-peak))
        if r['path']=='span':all_bytes+=30000000*w
    elif r['path']=='span':all_bytes+=w*peak*4
    return all_bytes/2**30
def assert_row(r,fields):
    for k,x in fields.items():
        y=float(r[k])
        assert np.isclose(x,y,rtol=1.e-9,atol=1.e-7),(r['key'],k,x,y)
def check(folder,samples):
    raw=E/'results'/folder/'raw'
    data=rows(guard(raw/'grid.csv'));f=verify_calibration(folder)
    z=np.load(guard(raw/'timeline.npz'))
    keys={r['key'] for r in data};assert len(data)==len(keys)
    assert set(z.files)=={k+s for k in keys for s in ('','_stat','_meta','_work')}
    if folder.startswith('main'):
        actual={(r['path'],int(r['grain_mib']),int(r['groups'])) for r in data if r['route']=='graph'}
        assert actual=={(path,mib,c) for path in ('full','span') for mib in (512,1024,1536,2048) for c in range(1,1+6144//mib)}
    take=set(samples)
    if 'best' in take:
        take.remove('best')
        for path in ('full','span'):
            for w in sorted(set(r['w'] for r in data)):
                pool=[r for r in data if r['status']=='ok' and r['route']=='graph' and r['path']==path and r['w']==w and float(r['fee_us'])==float(r['slow_pct'])==0]
                if pool:take.add(max(pool,key=lambda r:float(r['qps']))['key'])
    assert take<=keys,take-keys
    limits=rows(HERE/'limits.csv')
    n=sum(int(x['pages']) for x in limits);logical=sum(int(x['terms']) for x in limits)
    total=0;ok=passed=0
    for r in data:
        k=r['key'];path=r['path'];g=int(r['grain_mib']);pool=int(r['pool_mib']);w=int(r['w'])
        assert k=='_'.join(r[h] for h in ['route','path','grain_mib','groups','w','fee_us','slow_pct'])
        a=z[k];stats=z[k+'_stat'];m=z[k+'_meta'];work=z[k+'_work']
        np.testing.assert_array_equal(m[:,:4],np.column_stack((labels,d[labels][:,[13,15,20]])))
        front=check_front(r,f)
        mult=1+float(r['slow_pct'])/100
        arch,p=old()
        parts=arch[f'geometric_64_{g}']
        pieces=np.vstack([parts[parts[:,0]==i] for i in labels])
        prep=pieces[pieces[:,1]==0,3]*mult
        c=front+prep+.010
        eqt(m[:,4],c);eqt(m[:,5],p[labels,3]*mult);eqt(m[:,6],p[labels,4]);eqt(m[:,7],prep)
        eqt(m[:,8],float(r['fee_us'])/1000)
        eqt(work[:,[0,1,2,5]],pieces[:,[6,16,9,15]]*mult)
        eqt(work[:,4],(pieces[:,13]+pieces[:,14])*mult)
        assert (work[:,3]==0).all()
        lat=[];times=[];wire=[];useful=[]
        for rep,ids in enumerate(labels.reshape(2,16)):
            sub=a[np.isin(a[:,0],ids)]
            duration,t,b=dispatch(rep,g,pool,w,sub,c[16*rep:16*rep+16])
            if mult==1:rates(rep,g,b)
            else:
                seg=pieces[np.isin(pieces[:,0],ids)]
                eqt(b[:,8]-b[:,7],mult*seg[:,6])
                eqt(b[:,10]-b[:,9],mult*seg[:,9])
                eqt(b[:,16],mult*seg[:,7])
                eqt(b[:,17],np.maximum(b[:,16],seg[:,8]))
                eqt(b[:,9]-b[:,8],b[:,16]+b[:,12],2)
            if k in take:total+=media(rep,g,pool,path,sub,stats[rep])
            st=stats[rep]
            assert st[6]<=pool*256 and st[7]<=20000 and st[8]==int(limits[rep]['pages'])
            eqt(t,st[0]);eqt(t,st[2:5].sum())
            width=int(limits[rep]['span_bytes' if path=='span' else 'page_bytes'])
            assert abs(st[9]*3.e9-width)<.01
            lat.append(np.repeat(duration,64));times.append(t);wire.append(width);useful.append(int(limits[rep]['unique_bytes']))
        elapsed=sum(times);bw=np.array(useful)/np.array(times)/1.e6
        means=np.mean(lat,axis=1);vram=budget(r)
        avg=stats.sum(0)
        wf=sum(wire)/elapsed/1.e6;eff=sum(useful)/elapsed/1.e6
        status='+'.join(k for k,bad in [('memory',vram>7),('latency',max(means)>10)] if bad) or 'ok'
        gate=status=='ok' and min(bw)>1000
        assert r['status']==status and int(r['passed'])==int(gate)
        ok+=int(status=='ok');passed+=int(gate)
        assert_row(r,dict(vram_gib=vram,recall=19470/20480,qps=2048000/elapsed,qps0=1024000/times[0],qps1=1024000/times[1],
            mean_ms=np.mean(lat),p99_ms=np.percentile(lat,99),mean0=means[0],mean1=means[1],wire_gbs=wf,useful_gbs=eff,
            bw0=bw[0],bw1=bw[1],avg_qd=avg[5]/elapsed,max_qd=stats[:,7].max(),active_pct=100*avg[1]/elapsed,
            blocked_pct=100*avg[2]/elapsed,dry_pct=100*avg[3]/elapsed,full_pct=100*avg[4]/elapsed,
            active_util_pct=100*sum(wire)/1.e6/avg[1]/3072,payload_pct=100*sum(useful)/sum(wire),
            link_useful_pct=100*eff/3072,front_us=front.mean()*1000,prep_us=prep.mean()*1000,
            post_us=mult*pieces[:,[6,9]].sum()*1000/32,score_us=mult*pieces[:,7].sum()*1000/32,
            wait_us=a[:,11].sum()*1000/32,contention_us=a[:,12].sum()*1000/32,wall_us=elapsed*1000/32,
            pages_q=n/2048,wire_MB_q=sum(wire)/2048e6,useful_MB_q=sum(useful)/2048e6,
            hbm_payload_gbs=(sum(wire)+1024*logical)/elapsed/1.e6))
        if k in take:print('PASS event clock',k,total,'pages cumulative',flush=True)
    print('PASS independent schedules',folder,'checked',len(data),'eligible',ok,'over threshold',passed,'physical reads sampled',total)
if __name__=='__main__':check(sys.argv[1],sys.argv[2:])
