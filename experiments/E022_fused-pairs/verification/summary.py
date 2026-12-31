"""Compare the coordinator's four summary exports with the independently verified data."""
from reference import *
from math import isclose
def close(y,x):assert isclose(float(y),float(x),abs_tol=1e-7,rel_tol=1.e-10),(y,x)
def compare():
    folder=E/'analysis'
    runs=['main-001','confirm-001','repeat-001','parallel-001']
    raw={(run,r['ref_run'],r['case'],r['path']):r for run in runs for r in rows(guard(E/'results'/run/'raw/grid.csv'))}
    allrows=rows(folder/'sweep.csv');selected=rows(folder/'paired.csv');gpu=rows(folder/'gpu.csv')
    assert len(raw)==len(allrows)==74
    for group in (allrows,selected):
        for row in group:
            run,ref,case,path=(row[k] for k in ['run','ref_run','case','path'])
            x=raw[run,ref,case,path]
            c=raw[run,ref,'control',path]
            for k,v in x.items():
                if k in ('case','path','ref_run','key','status'):assert row[k]==v
                else:close(row[k],v)
            close(row['gain_pct'],100*(float(x['qps'])/float(c['qps'])-1))
            close(row['gain_gbs'],float(x['useful_gbs'])-float(c['useful_gbs']))
            for k in ['front','prep','score','post','wait','contention','wall']:
                close(row[k+'_delta_us' if k!='wall' else 'delta_us'],float(x[k+'_us'])-float(c[k+'_us']))
    relative=rows(folder/'vs_parallel.csv')
    assert len(relative)==96
    for a in relative:
        run,ref,path,case,baseline=(a[k] for k in ('run','ref_run','path','case','baseline'))
        x=raw[run,ref,case,path];c=raw['parallel-001',ref,baseline,path]
        close(a['gain_pct'],100*(float(x['qps'])/float(c['qps'])-1))
        close(a['gain_gbs'],float(x['useful_gbs'])-float(c['useful_gbs']))
        close(a['delta_us'],float(x['wall_us'])-float(c['wall_us']))
        if baseline=='parallel_cold' and case in ('fused','head'):
            print(run,path,case,'vs parallel_cold',round(float(a['gain_pct']),3))
    median={(r['run'],r['variant'],r['metric']):r for r in rows(V/'paired.csv')}
    for row in gpu:
        run,mode,path=(row[k] for k in ('run','mode','path'))
        label=dict(zip(runs,['gpu-001','gpu-002','gpu-002:repeat']))[run]
        for key,metric in [('publish_us','graph_'+path),('prep_dev_us','prep'),('prep_wall_us','prep_wall'),('cold_us','cold'),('hot_us','hot'),('tiles','tiles')]:
            ref=median[label,('head' if label.endswith('repeat') else 'fused') if mode=='base' else mode,metric]
            n=32 if metric=='tiles' else 1
            close(row[key],n*float(ref[('base' if mode=='base' else 'new')+'_us_or_tiles']))
            if mode!='base' and metric in ('hot','cold'):close(row[metric+'_pct'],ref['change_pct'])
    print('PASS',len(allrows),'grid',len(selected),'selected',len(relative),'alternative-baseline contrasts',len(gpu),'GPU medians')
if __name__=='__main__':compare()
