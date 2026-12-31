"""E050 numerical audit. Reads original records and archived SQs, runs no GPU or simulator."""
import argparse
from pathlib import Path
import statistics

import inputs as inp
from inputs import (E,R,A,ROOT,N,C,prior,read,archived,digest,eq,near,check,indexed,csvrows,
                    np,math,Counter,defaultdict)

assert __debug__, 'Run without -O'
RUNS = ['clock-'+s+'-001' for s in ('base','ivf','rlow','bang','spann','rhigh')]
DIRECT = 'clock-direct-001'
TICK = 3_000_000
GIB = 2**30


def table_by_label(path):
    return {k[0]:row for k,row in indexed(path,'label').items()}


def timing(lengths,b):
    weighted = [float(lengths[i//b]) for i in range(N)]
    return dict(qps=N*1e6/math.fsum(lengths),mean_ms=statistics.fmean(weighted)/1000,
                full_mean_ms=statistics.fmean(lengths[:N//b])/1000,
                p99_ms=sorted(weighted)[math.ceil((N-1)*.99)]/1000)


def graph_sens(name,level,b,h,d,special,lengths,sensitivity):
    waves,main,fence = special
    weights = [min(b,N-first) for first in range(0,N,b)]
    extra = dict(planner_us_wave=main.sum()/waves.sum(),waves=waves.sum(),
                 waves_weighted=waves.dot(weights)/N)
    for kind,prices in [('no_plan',np.zeros(len(waves))),('online',main),('host_fence',fence)]:
        lat = lengths-main+prices
        assert min(lat)>0
        stats = timing(lat,b)
        r = sensitivity.pop((level,str(b),kind))
        check(r,planner_us_batch=prices.mean(),planner_us_wave=prices.sum()/waves.sum(),
              **stats,pass_10ms=bool(stats['mean_ms']<=10),any_pct=d['wire_any_ps']/1e4/lat.sum(),
              useful_GBs=h['useful']/1e3/lat.sum())
        C['BANG sensitivity'] += 1
    return extra


def check_receipt(run_id):
    p = R/run_id
    r = read(p/'run.json')
    assert r['run_id']==run_id and r['experiment_id']=='E050'
    assert r['status']=='completed' and r['exit_code']==0
    if r['environment']['resource']=='gpu':
        assert not r['environment']['processes'] and '30m.gpu.lock' in r['environment']['lock']
    assert set(r['raw_sha256']) == {str(f.relative_to(ROOT)) for f in (p/'raw').rglob('*') if f.is_file()}
    for fn,sha in r['raw_sha256'].items():
        assert digest(ROOT/fn)==sha,fn
    C['receipts'] += 1
    C['archive hashes'] += len(r['raw_sha256'])


def clock(h,folder,row,cal,cal_digest,bybatch,sensitivity,direct,headers_only):
    name,m,b,level,nb = (h[k] for k in ('name','method','B','level','nb'))
    z, special = inp.workload(h,direct)
    assert h['price_sha']==cal_digest
    eq(z['batch'],np.sort(z['batch']))
    eq(np.unique(z['batch']),np.arange(nb))
    batch = z['batch']
    n = np.diff(z['cuts'])
    peak = int(max(n))
    pages = int(sum(n))
    vram = int(z['shared_bytes'])+int(z['private_bytes'])+32*peak
    missing = vram-h['vram']
    if missing:
        assert name=='rummy_b1024_L0' and missing==32*8192
        check(row,capacity_correction_B=missing)
    assert h['sqcq']+missing==peak*32
    check(row,method=m,B=b,W=1,level=level,recall=h['recall'],vram_GiB=vram/GIB,
          batch_count=nb,tail=N%b,label=name,run=folder.parent.name,source=h['source'])
    C['direct shapes' if direct else 'main shapes'] += 1
    C['direct rounds' if direct else 'main rounds'] += len(n)
    if vram>7*GIB:
        assert row['status']==h['status']=='vram'
        assert not any(row[k] for k in ('qps','mean_ms','any_pct','wire_GBs','useful_GBs','planner_us_batch'))
        assert not (folder/(name+'.json')).exists()
        C['direct vram' if direct else 'main vram'] += 1
        return None
    assert h['status']=='ready' and h['npages']==pages and h['rounds']==len(n)
    rec_file=ROOT/h['sq_input']
    rec=read(rec_file)
    assert rec['source']==h['source'] and rec['source_sha']==h['source_sha']
    assert rec['gpu_header']==digest(E.parent/'E039_gpu-ftl-sg3/results/stable-001/raw/source/src/gpu_ftl.hpp')
    assert rec['gpu_kernel']==digest(E.parent/'E046_motivation-sg3/code/queue.cu')
    if not headers_only:
        # Reuse only the T179 reviewer's streaming logical-page decoder and FTL interpolator.
        prior.verify_queue(dict(h,sq_sha=archived(rec_file)),z)
        C['direct decoded' if direct else 'main decoded'] += pages
    assert archived(folder/(name+'.txt'))==h['table_sha']
    t=np.loadtxt(folder/(name+'.txt'),dtype='i8',ndmin=2)
    assert t.shape==(len(n),8)
    eq(t[:,0],n)
    eq(t[:,1],batch)
    assert not t[:,4:6].any() and np.array_equal(t[:,2::2],t[:,3::2])
    for stage,offset,ftl in [('pre_us',2,'sq'),('post_us',6,'cq')]:
        overhead=prior.ftl_prices(cal,ftl,n)
        near(overhead.sum(),h[ftl+'_us'])
        assert np.all(z[stage]>=0)
        eq(t[:,offset],np.rint((z[stage]+overhead)*TICK))
    plan=z['planner_us']
    app=z['pre_us']+z['post_us']
    assert np.all(plan>=0) and np.all(plan<=app+1e-7)
    near(plan.sum(),h['planner_us'])
    near(app.sum(),h['app_us'])
    stat_file=folder/(name+'.json')
    archived(stat_file)
    d=read(stat_file)
    assert d['pages']==pages==d['hits']+d['sense'] and 0<d['peak_qd']<=min(peak,20000)
    assert d['rx']==4096*pages and d['wire_sum_ps']==21334*pages
    assert d['wire_sum_ps']<=16*d['wire_any_ps'] and 3*d['wire_any_ps']<=d['live_time']
    wall=d['wall']
    gpu=int(t[:,2].sum()+t[:,6].sum())
    assert d['gpu']==d['nominal']==gpu
    assert 0<=wall-gpu-d['live_time']<=2*len(n)
    assert len(d['batches'])==nb
    ends=[0]+[x[1] for x in d['batches']]
    assert ends[-1]==wall and ends[:-1]==[x[0] for x in d['batches']]
    lat=np.diff(ends)/TICK
    counts=np.bincount(batch)
    sums=lambda costs:np.add.reduceat(costs,np.r_[0,counts.cumsum()[:-1]])
    billing=sums(t[:,2]+t[:,6])/TICK
    app_by=sums(app)
    planned=sums(plan)
    assert np.all(lat>billing)
    if not direct:
        for j in range(nb):
            r=bybatch.pop((name,str(j)))
            check(r,size=min(b,N-b*j),rounds=counts[j],latency_us=lat[j],
                  app_us=app_by[j],planner_us=planned[j],ftl_us=billing[j]-app_by[j],
                  hbf_us=lat[j]-billing[j])
        C['main batches']+=nb
    else:
        C['direct batches']+=nb
    stats=timing(lat,b)
    outcome='pass' if stats['mean_ms']<=10 else 'latency'
    C[('direct ' if direct else 'main ')+outcome]+=1
    useful=int(z['useful_bytes'].sum())
    long=int(n[np.r_[True,np.diff(batch)!=0]].sum()) if m in ('fusion','ivf') else 0
    assert h['useful']==useful and h['long_bytes']==long*4096
    stats.update(status=outcome,interval_ms=wall/(3e9*nb),useful_GBs=useful*3000/wall,
        wire_GBs=pages*4096*3000/wall,long_GBs=long*4096*3000/wall,any_pct=d['wire_any_ps']*300/wall,
        channel_pct=pages*21334*300/(16*wall),channels_when_active=pages*21334/d['wire_any_ps'],
        gpu_and_control_pct=gpu*100/wall,rx_pct=pages*4096*100/wall,inflight_pct=d['live_time']*100/wall,
        peak_qd=d['peak_qd'],no_wait_qps=N*3e12/gpu,wall_ms=wall/3e9,gpu_ms=gpu/3e9,
        contention_ms=0.,any_ms=d['wire_any_ps']/1e9,exposed_ms=(wall-gpu)/3e9,
        ack_hash=str(d['ack_hash']),hits=d['hits'],pages_q=pages/N,sense_q=d['sense']/N,
        rounds_batch=len(n)/nb,useful_Bq=useful/N,planner_us_batch=plan.sum()/nb,
        planner_us_round=plan.mean(),app_us_batch=app.sum()/nb,ftl_us_batch=(h['sq_us']+h['cq_us'])/nb,
        hbf_us_batch=d['live_time']/(TICK*nb),planner_pct=plan.sum()*3e8/wall,long_pages_q=long/N)
    if m=='bang':
        stats.update(graph_sens(name,level,b,h,d,special,lat,sensitivity))
    check(row,**stats)
    return stats


def select(grid,stats,pairs,ready):
    for target in ('best','full_fit','unconstrained','b64'):
        out=table_by_label(A/(target+'.csv'))
        allowed=defaultdict(list)
        for name,r in stats.items():
            if not r:
                continue
            b=int(grid[name]['B'])
            if target=='b64' and b!=64:continue
            if target in ('best','full_fit') and r['mean_ms']>10:continue
            if target=='full_fit' and r['full_mean_ms']>10:continue
            allowed[grid[name]['method'],grid[name]['level']].append(name)
        winners={k:max(v,key=lambda n:stats[n]['qps']) for k,v in allowed.items()}
        assert set(winners.values())==set(out)
        for name,row in out.items():
            assert {k:v for k,v in grid[name].items() if v}=={k:v for k,v in row.items() if v}
        if ready:assert len(winners)==10
        print(target, ' '.join(f"{key}={stats[key]['qps']:.3f}" for key in sorted(out)))
        if target=='best':
            best=winners
    for name in stats:
        row=grid[name]
        r=stats[name]
        if not r:continue
        m,l,b=row['method'],row['level'],row['B']
        if m=='bang' and r['status']=='pass' and ('spann',l) in best:
            other=stats[best['spann',l]]
            gap=(other['wall_ms']-r['wall_ms'])*1000/r['waves']
            budget=(10-r['mean_ms'])*1000/r['waves_weighted']
            check(row,qps_headroom_us_wave=gap,latency_headroom_us_wave=budget,joint_headroom_us_wave=min(gap,budget))
        if l=='L0':
            s=stats.get(name[:-1]+'1')
            if not s:continue
            assert r['pages_q']>=s['pages_q'] and r['useful_Bq']==s['useful_Bq']
            delta = {k+'_delta_L1_minus_L0':s[k]-r[k] for k in
                     ('mean_ms','useful_GBs','any_pct','planner_us_batch','app_us_batch','ftl_us_batch',
                      'hbf_us_batch','pages_q','sense_q')}
            check(pairs.pop((m,b)),qps_L0=r['qps'],qps_L1=s['qps'],
                  both_pass=bool(r['status']==s['status']=='pass'),
                  qps_change_pct=100*(s['qps']/r['qps']-1),pages_saved_pct=100*(1-s['pages_q']/r['pages_q']),**delta)
            C['pairs']+=1
    assert not pairs
    for l in ('L0','L1'):
        if ('bang',l) in best and ('spann',l) in best:
            ratio=stats[best['bang',l]]['qps']/stats[best['spann',l]]['qps']
            print('H080',l,'BANG/SPANN',round(ratio,5),'above one',ratio>1)


def parity(grid):
    src=R/'parity-001/raw'
    check_receipt('parity-001')
    for f in src.glob('*.full.json'):
        name=f.name.split('.')[0]
        assert f.read_bytes()==(src/(name+'.fast.json')).read_bytes()
        main=R/grid[name]['run']/'raw'
        d=read(f)
        if (src/(name+'.txt')).exists():
            assert d['batches']==read(main/(name+'.json'))['batches'][:1]
            lines=(main/(name+'.txt')).read_text().splitlines()
            assert (src/(name+'.txt')).read_text().splitlines()==[r for r in lines if r.split()[1]=='0']
            C['first-batch cross-checks']+=1
        else:
            assert f.read_bytes()==(main/(name+'.json')).read_bytes()
            C['full-stream cross-checks']+=1
        C['cross-checked pages']+=d['pages']
    assert C['full-stream cross-checks']==14 and C['first-batch cross-checks']==8


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--preview',action='store_true',help='use the available partial grid and postpone multi-GB SQ reads')
    options=args.parse_args()
    assert __debug__
    expected=inp.inputs()
    grid=table_by_label(A/'grid.csv')
    direct=table_by_label(A/'direct_spann.csv')
    bybatch=indexed(A/'batches.csv','label','batch')
    pairs=indexed(A/'paired.csv','method','B')
    sensitivity=indexed(A/'bang_sensitivity.csv','level','B','mode')
    if not options.preview:
        assert len(grid)==146 and len(direct)==20
        assert set(grid)=={f'{m}_b{b}_{l}' for m,b in expected for l in ('L0','L1')}
    cal=read(prior.PRICES)
    cal_digest=archived(prior.PRICES)
    stats={}
    alt={}
    used_runs=set()
    for rid in RUNS+[DIRECT]:
        separate=rid==DIRECT
        rows=direct if separate else grid
        if options.preview and rid not in {r['run'] for r in rows.values()}:continue
        check_receipt(rid)
        src=R/rid/'raw'
        manifest=read(src/'manifest.json')
        assert archived(ROOT/manifest['exe'])==manifest['executable']
        assert manifest['exe']=='experiments/E047_h200-comparison/results/build-001/raw/replay'
        for h in manifest['jobs']:
            name=h['name']
            collection=alt if separate else stats
            assert name not in collection and name in rows
            assert h==read(src/(name+'.meta.json'))
            collection[name]=clock(h,src,rows[name],cal,cal_digest,bybatch,sensitivity,separate,options.preview)
            for k in ('source','sq_input'):
                if k in h:
                    used_runs.add(Path(h[k]).relative_to(R.relative_to(ROOT)).parts[0])
        print('verified',rid,len(manifest['jobs']),flush=True)
    assert grid.keys()==stats.keys() and direct.keys()==alt.keys() and not bybatch and not sensitivity
    select(grid,stats,pairs,not options.preview)
    for name in direct:
        assert bool(alt[name])==bool(stats[name])
        assert direct[name]['vram_GiB']==grid[name]['vram_GiB']
        if alt[name]:
            assert alt[name]['pages_q']==stats[name]['pages_q']
            assert alt[name]['useful_Bq']==stats[name]['useful_Bq']
    direct_winner=max((k for k,r in alt.items() if r and r['status']=='pass'),key=lambda k:alt[k]['qps'])
    print('alternate issue order',direct_winner,alt[direct_winner]['qps'])
    parity(grid)
    if not options.preview:
        for rid in sorted(used_runs|{'bang-build-001','ivf-plan-001'}):
            check_receipt(rid)
    print('Accounting',dict(C))
    print('PREVIEW ONLY' if options.preview else 'PASS: complete grid, private/shared issue and online planner billing, serial timing, selections, direct order and backend parity.')


if __name__=='__main__':
    main()
