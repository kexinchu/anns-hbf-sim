"""Capacity, work and concurrency limits for the five matched E022 clocks."""
from pathlib import Path
import csv,json
out=Path(__file__).resolve().parent
e=out.parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,rows):
    with (out/p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
cfg=json.loads((e/'configs/grid.json').read_text())
def raw(p):
    assert json.loads((p/'run.json').read_text())['status']=='completed'
    return p/'raw'
sim=raw(e/'results/replay-001')
rows=read(sim/'grid.csv')
by={r['case']:{k:float(v) for k,v in r.items() if k!='case' and v} for r in rows}
cases=cfg['configs']
q=cfg['queries'];B=cfg['batch'];T=cfg['target_gbs'];qd=cfg['qd']
budget=[];stages=[]
for case,(run,key) in cases.items():
    d=by[case]
    arch=raw(e.parent/'E022_fused-pairs/results'/run)
    old,=[r for r in read(arch/'grid.csv') if r['key']==key]
    assert old['status']=='ok' and float(old['vram_gib'])<=cfg['budget_gib'] and float(old['recall'])==9735/10240
    assert float(old['mean0'])<=10 and float(old['mean1'])<=10
    rate=d['useful_gbs'];pages=d['pages'];byte_q=d['useful_bytes']/q;page_bytes=d['useful_bytes']/pages
    wire_q=d['wire_bytes']/q;target=T*1e9/byte_q
    cycle=B*1e6/target
    pps=pages/(d['ms']*.001)
    lifetime=d['residence_us']
    assert abs(pps*lifetime/1e6-d['avg_qd'])<1e-5
    assert abs(pps*page_bytes/1e9-rate)<1e-8
    tpps=T*1e9/page_bytes;limit=qd*1e6/tpps
    stage={k:d[k+'_us'] for k in ('front','score','other','contention','wait')}
    wall=d['wall_us'];serial=stage['front']+stage['score']+stage['other']
    assert abs(wall-sum(stage.values()))<1.e-5
    scored=int(old['scored'])/q
    floor=scored*1040*B/(cfg['hbm_gbs']*1000)
    payload=d['useful_bytes']/d['wire_bytes']
    busy=d['wire_gbs']/(d['live_pct']/100)/cfg['link_gbs']
    assert abs(rate-cfg['link_gbs']*busy*payload*d['live_pct']/100)<1e-6
    req_write=wire_q*target/1e9
    req_read=scored*1040*target/1e9
    budget.append(dict(case=case,qps=d['qps'],gbs=rate,pct_of_link=rate/cfg['link_gbs']*100,
        credit_active_pct=d['live_pct'],active_wire_pct=busy*100,payload_pct=payload*100,
        mb_q=byte_q/1e6,wire_mb_q=wire_q/1e6,pages_q=pages/q,useful_bytes_page=page_bytes,
        current_mpps=pps/1e6,target_mpps=tpps/1e6,current_sensing=d['mean_sensing'],target_sensing=tpps*cfg['sense_us']/1e6,
        residence_us=lifetime,max_target_us=limit,max_extra_us=limit-cfg['sense_us'],
        target_qd_same_lifetime=tpps*lifetime/1e6,full_qd_same_lifetime_gbs=qd*page_bytes/lifetime/1000,
        needed_bytes_same_rate=T*1e9/pps,sense_only_gbs=page_bytes*min(cfg['banks'],qd)/cfg['sense_us']/1000,
        rx_payload_ceiling_gbs=cfg['rx_gbs']*payload,scored_q=scored,
        target_qps=target,target_batch_us=cycle,reduce_batch_pct=100*(1-cycle/wall),gap_us=wall-cycle,
        no_wait_no_contention_us=serial,no_wait_no_contention_gbs=byte_q*B/serial/1000,
        min_score_us=floor,unchanged_other_min_us=floor+stage['front']+stage['other'],
        target_write_gbs=req_write,target_read_gbs=req_read,target_hbm_gbs=req_read+req_write,
        model_hbm_pct=100*(req_read+req_write)/cfg['hbm_gbs']))
    v=dict(case=case,wall_us=wall)
    for k,val in stage.items():
        v[k+'_us']=val;v[k+'_pct']=100*val/wall
    for k in ['front','prep','cq','tail']:
        v['billed_'+k+'_us']=float(old[k+'_us'])
    assert abs(v['billed_front_us']+v['billed_prep_us']+10-stage['front'])<1e-5
    assert abs(v['billed_cq_us']+v['billed_tail_us']-stage['other'])<1e-5
    stages.append(v)
save('limits.csv',budget);save('stages.csv',stages)
hold=by['head_span']
checks=[]
for name,r in by.items():
    checks.append(dict(case=name,scope='storage' if name.startswith('supply') else 'system',
        diagnostic=int(name not in cases),useful_gbs=r['useful_gbs'],wire_gbs=r['wire_gbs'],
        qps=r.get('qps',''),relative_to_head_pct=100*(r['useful_gbs']/hold['useful_gbs']-1) if 'qps' in r else '',
        mean_ms=r.get('mean_ms',''),p99_ms=r.get('p99_ms',''),avg_qd=r['avg_qd'],bank_us=r['bank_us'],
        mean_sensing=r['mean_sensing'],residence_us=r['residence_us']))
save('comparison.csv',checks)
assert by['supply_span']['useful_gbs']<T and by['supply_nobank_span']['useful_gbs']>T
assert all(v['no_wait_no_contention_gbs']<T for v in budget)
print('PASS fixed workload, billing and utilization identities',len(budget),len(checks))
