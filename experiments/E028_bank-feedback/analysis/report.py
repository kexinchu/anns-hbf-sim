"""Derive the main, cache-control and prefix-selection tables from frozen runs."""
from pathlib import Path
import json,csv,sys,statistics
e=Path(__file__).resolve().parents[1]
a=e/'analysis'
cfg=json.loads((e/'configs/grid.json').read_text())
def read(run,file='grid.csv'):
    d=e/'results'/run
    assert json.loads((d/'run.json').read_text())['status']=='completed'
    with (d/'raw'/file).open() as f:
        return [{k:(v if k=='case' else float(v)) for k,v in row.items()} for row in csv.DictReader(f)]
def write(name,rows):
    with (a/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def single(rows,**filters):
    found=[r for r in rows if all(r[k]==v for k,v in filters.items())]
    assert len(found)==1,filters
    return found[0]
def pick(rows,k='qps'):
    return max((r for r in rows if r['passed']),key=lambda r:r[k])
def gain(r,base,k='qps'):return (r[k]/base[k]-1)*100
def summary(run):
    grid=read(run)
    base=single(grid,case='span',slots=2)
    assert base['qps']==single(grid,case='span',slots=0)['qps']
    assert abs(base['qps']-34942.36011683243)<1e-6
    jobs=[r for r in grid if r['case']=='feedback']
    assert len(jobs)==35 and sum(r['passed'] for r in jobs)>0
    for r in grid:
        assert r['pages']==31143678 and r['initial_bytes']==68008274*1024 and 0<=r['first_hits']<=r['pages']
        assert r['passed']==int(max(r['mean0'],r['mean1'])<=10 and r['vram_gib']<=7)
        assert r['re_sense']==r['supplements']-r['hits'] and r['sense']==r['pages']-r['first_hits']+r['re_sense']
        assert abs(r['wall_us']-sum(r[q+'_us'] for q in 'front wait decision scheduling score other stall'.split()))<1e-6
        r.update(first_wire_B_page=base['wire_bytes']/base['pages']*r['P']/1024,
                 follow_pct=100*r['supplements']/r['pages'],repeat_pct=100*r['re_sense']/r['pages'],
                 wire_MB_q=r['wire_bytes']/2048e6,useful_MB_q=r['useful_bytes']/2048e6,
                 skip_pct=100*(1-r['wire_bytes']/base['wire_bytes']),scores_saved_pct=100*(1-r['surviving_refs']/base['surviving_refs']),
                 qps_change_pct=gain(r,base),bw_change_pct=gain(r,base,'useful_gbs'),
                 extra_us=r['wall_us']-base['wall_us'],repeat_q=r['re_sense']/2048,avoided_q=r['hits']/2048)
        floor=sum(r[k+'_us'] for k in ['front','other','decision','score'])
        r.update(no_wait_no_dispatch_us=floor,no_wait_no_dispatch_qps=64e6/floor,
                 feedback_budget_us=base['wall_us']-floor+r['decision_us'])
    print(run,'passed' ,int(sum(r['passed'] for r in jobs)),'of',len(jobs))
    for k in ['qps','useful_gbs','hit_pct','hits','skip_pct']:
        r=pick(jobs,k)
        print(k,*(f"{x}={r[x]:.4f}" for x in ['P','grain',k,'qps_change_pct','bw_change_pct','mean_ms','hit_pct']))
    return base,jobs
if __name__=='__main__':
    base,jobs=summary(sys.argv[1] if len(sys.argv)>1 else 'grid-001')
    if len(sys.argv)>1:sys.exit(0)
    ordered=sorted(jobs,key=lambda r:(r['P'],r['grain']))
    write('sweep.csv',[base]+ordered)
    best=[]
    for p in cfg['P']:
        group=[r for r in ordered if r['P']==p]
        for k in ('supplements','surviving_refs','wire_bytes','useful_bytes'):assert len({r[k] for r in group})==1
        if any(r['passed'] for r in group):best.append(pick(group))
    write('best.csv',[base]+best)
    write('cost.csv',[{k:r[k] for k in 'P grain front_us decision_us scheduling_us score_us other_us wait_us stall_us wall_us extra_us qps no_wait_no_dispatch_us no_wait_no_dispatch_qps feedback_budget_us'.split()} for r in [base]+best])
    print('H042',sum(x['passed'] and x['qps']>base['qps'] and x['useful_gbs']>base['useful_gbs'] for x in ordered))
    diagnostics=[]
    for run in ('diag-001','selected-001'):
        for r in read(run):
            c=single(jobs,grain=r['grain'],P=r['P'])
            assert all(c[k]==r[k] for k in ('wire_bytes','useful_bytes','supplements','surviving_refs'))
            diagnostics.append(dict(run=run,kind='free GPU feedback' if r['case']=='free' else ['no cache','1 slot','','perfect suffix'][int(r['slots'])],
                P=r['P'],grain=r['grain'],hits=r['hits'],hit_pct=r['hit_pct'],re_sense=r['re_sense'],qps=r['qps'],double_qps=c['qps'],
                relative_to_2slot_pct=gain(r,c),relative_to_span_pct=gain(r,base),mean_ms=r['mean_ms'],p99_ms=r['p99_ms'],
                useful_gbs=r['useful_gbs'],wire_gbs=r['wire_gbs'],passed=r['passed']))
    write('controls.csv',diagnostics)
    _,cold=summary('cold-001')
    write('sensitivity.csv',[dict(P=r['P'],grain=r['grain'],qps=r['qps'],cold_qps=single(cold,P=r['P'],grain=r['grain'])['qps'],
        useful_gbs=r['useful_gbs'],cold_gbs=single(cold,P=r['P'],grain=r['grain'])['useful_gbs']) for r in ordered])
