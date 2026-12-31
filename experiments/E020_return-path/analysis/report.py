"""Account separately for payload, wall time and sensitivity. Run at repository root."""
import json,csv
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1]
A=E/'analysis'
def raw(name):
    r=E/'results'/(name+'-001')
    assert json.loads((r/'run.json').read_text())['status']=='completed'
    return r/'raw'
def read(name,file='grid.csv'):
    with (raw(name)/file).open() as f:
        return [{k:v if k in ['key','path','policy','status','payload'] else float(v) for k,v in r.items()}
                for r in csv.DictReader(f)]
def write(file,rows):
    with (A/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def pick(rows,**filters):
    return [r for r in rows if all(r[k]==v for k,v in filters.items())]
def best(rows,**filters):
    return max(pick(rows,status='ok',**filters),key=lambda r:r['qps'])
def change(a,b):return 100*(a/b-1)
t=json.loads((raw('owners')/'summary.json').read_text())['totals']
N,U,L,P,Q,H=[t[k] for k in ('n','distinct','records','pairs','b','hits')]
assert Q==2048 and H==19470 and U<=P<=L
main,detail,bounds=map(read,['primary','detail','bounds'])
assert [len(x) for x in [main,detail,bounds]]==[31,62,3]
allrows=main+detail+bounds
assert len({r['key'] for r in allrows})==len(allrows)
useful=U*1024/Q/1e6
for r in allrows:
    assert r['status']==('ok' if r['vram_gib']<=7 and r['mean_ms']<=10 else 'mean')
    assert r['recall']==H/Q/10 and r['pages_q']==N/Q
    np.testing.assert_allclose([r['qps'],r['useful_gbs'],r['wire_gbs'],r['hbm_payload_gbs'],r['batch_us']],
        [Q*1000/r['elapsed_ms'],useful*r['qps']*.001,r['wire_MB_q']*r['qps']*.001,
         (r['hbm_read_MB_q']+r['hbm_write_MB_q'])*r['qps']*.001,64e6/r['qps']],rtol=1.e-10)
    if r['path'] in ['full','span','mask']:
        assert abs(sum(r[k+'_us'] for k in ('front','score','post','front_idle','contention'))-r['batch_us'])<1e-5
    else:
        assert abs(sum(r[k+'_us'] for k in ('front','post','front_idle'))-r['batch_us'])<1e-5
        assert r['score_us']<=r['batch_us']
full,mask,span,direct,engine=[best(main,path=p) for p in ('full','mask','span','direct','engine')]
fine=best(detail,policy='fine')
paired=pick(detail,policy='paired')
keys=['full','mask','span','direct','fine','engine']
choices=[full,mask,span,direct,fine,engine]+paired
for a in ['landed_busy','landed_free']:
    control=best(paired,path=a)
    np.testing.assert_allclose([control[k] for k in ('qps','mean_ms','p99_ms','score_us')],
                               [direct[k] for k in ('qps','mean_ms','p99_ms','score_us')],rtol=1.e-11)
fit=pick(read('primary','gpu_fit.csv'),shards=direct['shards'])
assert len(fit)==32 and direct['shards']==32
# Required HBM throughput for the simultaneous one-read path to remain compute limited.
needed=max(r['cold_mb']*fine['sm_fraction']/r['hot_ms'] for r in fit)
assert needed < 1800
def augment(r):
    return dict(r,gain_pct=change(r['qps'],full['qps']),qps0_gain_pct=change(r['qps0'],full['qps0']),
        qps1_gain_pct=change(r['qps1'],full['qps1']),vs_mask_pct=change(r['qps'],mask['qps']),
        hbm_write_gbs=r['hbm_write_MB_q']*r['qps']/1000,hbm_read_gbs=r['hbm_read_MB_q']*r['qps']/1000,
        saved_payload_pct=-change(r['hbm_payload_MB_q'],full['hbm_payload_MB_q']),
        saved_batch_us=full['batch_us']-r['batch_us'],over_1000=r['useful_gbs']>1000 and r['status']=='ok')
write('sweep.csv',[augment(r) for r in allrows])
write('selection.csv',[dict(label=k,**augment(r)) for k,r in zip(keys+[a['path'] for a in paired],choices)])
for r in choices:
    v=augment(r)
    print('%-34s'%r['key'],*(f'{v[k]:.3f}' for k in 'qps mean_ms p99_ms useful_gbs wire_gbs gain_pct qps0_gain_pct qps1_gain_pct hbm_write_gbs hbm_read_gbs control_us batch_us'.split()))
o=read('order','timing.csv')
a,b=[sum(x[k+'_ticks'] for x in o)/3e9 for k in ('full','mask')]
assert sum(x['n'] for x in o)==N and sum(x['selected'] for x in o)==U
target=64*useful
fee=read('fee','fees.csv')
assert len(fee)==16
for p,v in [('direct',direct),('engine',engine)]:
    x=pick(fee,path=p)
    assert x[0]['qps']==v['qps'] and all(j['qps']<=i['qps'] for i,j in zip(x,x[1:]))
port=read('port','port.csv')
assert len(port)==25
s=dict(effective_MB_q=useful,needed_qps=1e6/useful,allowed_us_per_batch=target,
    needed_Mpages=N/(U*1024)*1e6,needed_Gpairs=P/(U*1024)*1e3,
    dedup_pct=-change(P,L),selected_fraction=U/(4*N),isolated_full_ms=a,isolated_mask_ms=b,
    isolated_change_pct=change(b,a),mask_new_us=mask['control_us']-full['control_us'],
    mask_idle_delta_us=mask['front_idle_us']-full['front_idle_us'],
    mask_contention_saved_us=full['contention_us']-mask['contention_us'],
    mask_net_us=full['batch_us']-mask['batch_us'],fine_required_HBM_gbs=needed,
    main_pass=sum(x['status']=='ok' for x in main),detail_pass=sum(x['status']=='ok' for x in detail),
    H026=mask['qps']>=1.05*full['qps'],H027=direct['useful_gbs']>1000)
assert abs(s['mask_net_us']-(s['mask_contention_saved_us']-s['mask_idle_delta_us']-s['mask_new_us']))<1e-5
(A/'limits.json').write_text(json.dumps(s,indent=2)+'\n')
print(json.dumps(s,indent=2))
