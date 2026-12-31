"""T080. Recompute target rates from aggregate bytes, clock ticks and scored rows."""
from independent import *
cfg=read(E/'configs/grid.json')
obs=np.load(V/'independent.npz')
def by(name):return {r['case']:r for r in rows(E/'analysis'/name)}
def equivalent(row,expected):
    assert set(row)==set(expected)|{'case'},(row,expected)
    for k,v in expected.items():close(row[k],v,1.e-6)
limits,stages=by('limits.csv'),by('stages.csv')
assert set(limits)==set(stages)==set(cfg['configs'])
for case in limits:
    g,y,stats=source(case)
    assert g['status']=='ok' and float(g['vram_gib'])<7 and max(float(g['mean0']),float(g['mean1']))<=10
    assert float(g['recall'])==9735/10240
    x=obs[case+'_0']+obs[case+'_1']
    wall=x[0]/3e6/32;live=x[1]/3e6/32
    # Fixed bytes per B64. All times in µs and admissible rates in B/µs.
    pages=x[-2]/32;wire=x[11]/32;useful=x[-1]/32;reads=int(g['scored'])*1040/32
    cycles=useful/2.e6;scale=wall/cycles
    rate=useful/wall/1e3;count=pages/wall
    duration=x[2]/3e6/x[-2];readers=pages*20/wall
    qps=64e6/wall;quota=20000*cycles/pages
    def actual(k):return float(g[k+'_us'])
    billed={'billed_'+k+'_us':actual(k) for k in ('front','prep','cq','tail')}
    components=dict(front=actual('front')+actual('prep')+10,score=actual('score'),
                    other=actual('cq')+actual('tail'),wait=actual('wait'),contention=actual('contention'))
    st=dict(wall_us=wall,**billed)
    for k,t in components.items():st[k+'_us']=t;st[k+'_pct']=100*t/wall
    equivalent(stages[case],st)
    serial=wall-components['wait']-components['contention']
    readtime=reads/4.8e6
    expected=dict(qps=qps,gbs=rate,pct_of_link=rate/30.72,credit_active_pct=100*live/wall,
        active_wire_pct=wire/(30720*live),payload_pct=100*useful/wire,mb_q=useful/64e6,
        wire_mb_q=wire/64e6,pages_q=pages/64,useful_bytes_page=useful/pages,
        current_mpps=count,target_mpps=scale*count,current_sensing=readers,target_sensing=readers*scale,
        residence_us=duration,max_target_us=quota,max_extra_us=quota-20,
        target_qd_same_lifetime=x[2]/x[0]*scale,full_qd_same_lifetime_gbs=rate*20000/(x[2]/x[0]),
        needed_bytes_same_rate=scale*useful/pages,sense_only_gbs=rate*20000/readers,
        rx_payload_ceiling_gbs=3000*useful/wire,scored_q=reads/1040/64,target_qps=qps*scale,
        target_batch_us=cycles,reduce_batch_pct=100*(scale-1)/scale,gap_us=wall-cycles,
        no_wait_no_contention_us=serial,no_wait_no_contention_gbs=rate*wall/serial,
        min_score_us=readtime,unchanged_other_min_us=readtime+components['front']+components['other'],
        target_write_gbs=wire/cycles/1000,target_read_gbs=reads/cycles/1000,
        target_hbm_gbs=(wire+reads)/cycles/1000,model_hbm_pct=(wire+reads)/(cycles*48000))
    equivalent(limits[case],expected)
    print('PASS',case,'target µs',cycles,'no-wait no-HBM-contention GB/s',expected['no_wait_no_contention_gbs'],
          'HBM GB/s',expected['target_hbm_gbs'])
comp=by('comparison.csv')
grid={r['case']:r for r in rows(guard(E/'results/replay-001/raw/grid.csv'))}
assert set(grid)==set(comp)
for key,r in comp.items():
    assert int(r['diagnostic'])==int(key not in limits)
    assert r['scope']==('storage' if key.startswith('supply') else 'system')
    for k,v in r.items():
        if k in grid[key]:assert v==grid[key][k]
    if r['scope']=='system':
        close(r['relative_to_head_pct'],100*(float(r['qps'])/float(comp['head_span']['qps'])-1))
    else:assert r['relative_to_head_pct']==''
print('PASS rates, GPU critical path, target and link identities, comparisons')
