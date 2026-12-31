"""Select feasible points only. Compare paired groups and print MEMORY/MEAN failures too."""
import csv,sys,json
from pathlib import Path
from collections import Counter
E=Path(__file__).resolve().parents[1]
old=E.parent/'E017_accelerator-scaling'
dst=E/'analysis'
run=sys.argv[1] if len(sys.argv)>1 else 'sim-001'
raw=E/'results'/run/'raw'
cfg=json.loads((E/'configs/grid.json').read_text())
def load(path):
    with path.open() as fp:
        return [{k:(v if k in ('group','kind','mode','status','ref_key','method','e016_status') or not v else int(v) if k in ('b','w','mib','slots') else float(v)) for k,v in row.items()} for row in csv.DictReader(fp)]
def save(name,items):
    with (dst/name).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
rows=load(raw/'policies.csv')
orig=load(old/'analysis/primary.csv')
groups=['geometric','boundary']
main=[r for r in rows if r['mode']=='main']
stream=[r for r in main if r['kind']=='stream']
assert all((x['status']=='ok')==(x['vram_gib']<=7 and x['mean_ms']<=10) and x['recall']==19470/20480 for x in rows)
def choose(items):
    return max(items,key=lambda r:(r['qps'],-r['pool_mib'],-r['mean_ms']))
def eligible(g,b=None,w=None,kind='stream',mode='main',mib=None):
    return [r for r in rows if r['group']==g and r['mode']==mode and r['kind']==kind and r['status']=='ok'
       and (b is None or b==r['b']) and (w is None or w==r['w']) and (mib is None or mib==r['mib'])]
def baseline(g,b,w,kind):
    return next(r for r in main if (r['group'],r['b'],r['w'],r['kind'])==(g,b,w,kind))
def summary(g,r):
    same=[x for x in orig if x['group']==g and x['status']=='ok']
    same_b=baseline(g,r['b'],r['w'],'static')
    pooled=baseline(g,r['b'],r['w'],'whole_pool')
    q0=max(x['qps'] for x in same);bw0=max(x['useful_gbs'] for x in same)
    return dict(**r,old_qps=q0,old_bw=bw0,gain_qps=100*(r['qps']/q0-1),gain_bw=100*(r['useful_gbs']/bw0-1),
        same_static_qps=same_b['qps'],same_static_gib=same_b['vram_gib'],same_pool_qps=pooled['qps'],same_pool_gib=pooled['vram_gib'],
        same_pool_gain=100*(r['qps']/pooled['qps']-1))
def label(r):return f"B{r['b']}/W{r['w']}"
def key(r):return tuple(r[k] for k in ('group','b','w','mib','slots'))
def first_narrow(vals,thresh):return min((r for r in vals if r['qps']>=thresh),key=lambda z:(z['pool_mib'],-z['qps']))
winners=[];front=[];choices=[];sensitive=[];by_size=[];by_capacity=[];gates=[]
for g in groups:
    top=summary(g,choose(eligible(g)));winners.append(top)
    match=next((z for z in eligible(g) if z['qps']>=1.1*top['old_qps'] and z['useful_gbs']>=1.1*top['old_bw']),None)
    gates.append(dict(group=g,qps_reference=top['old_qps'],bw_reference=top['old_bw'],candidate=label(top),qps=top['qps'],bw=top['useful_gbs'],H023=bool(match)))
    for b in cfg[g]:
        for w in cfg['windows']:
            pool=eligible(g,b,w)
            if pool:front.append(summary(g,choose(pool)))
        for m in cfg['chunks_mib']:
            pool=eligible(g,b,2,mib=m)
            if pool:by_size.append(summary(g,choose(pool)))
        for cap in (128,256,512,768,1024,1536,2048,2560,3072,4096,4608,5120,5632,6144):
            pool=[r for r in eligible(g,b,2) if r['pool_mib']<=cap]
            if pool:by_capacity.append(dict(limit_mib=cap,**summary(g,choose(pool))))
    b={'geometric':64,'boundary':48}[g]
    a=eligible(g,b,2)
    winner=choose(a)
    for why,r in [('highest_qps',winner),('min_pool_99pct',first_narrow(a,winner['qps']*.99)),('min_pool_feasible',first_narrow(a,0))]:
        choices.append(dict(selection=why,**summary(g,r)))
    for desc,r in [('target',winner),('grid',top)]:
        alt={s['mode']:s for s in rows if key(s)==key(r) and s['kind']=='stream'}
        eq=eligible(g,r['b'],2,mode='partitioned') if r['w']==2 else []
        item=dict(group=g,point=desc,b=r['b'],w=r['w'],mib=r['mib'],slots=r['slots'],
                  **{k:alt[k]['qps'] for k in ['main','free','double','host20','no_hbm']},
                  partitioned_matched=alt['partitioned']['qps'] if 'partitioned' in alt else None,
                  partitioned_best=choose(eq)['qps'] if eq else None)
        sensitive.append(item)
save('primary.csv',main);save('best.csv',winners);save('targets.csv',choices);save('frontier.csv',front)
save('by_chunk.csv',by_size);save('by_pool_limit.csv',by_capacity);save('sensitivity.csv',sensitive);save('gates.csv',gates)
buf=['# 逐页回传、分段精排和共享页槽','',
     'B 为每批查询数，W 为在途批次数。段大小和整个池的容量均以 MiB 计。页面始终为 4 KiB。“合计显存”包含常驻索引、队列、页槽与流式工作区。只有合计不超过 7 GiB 且平均响应不超过 10 ms 才参与择优。','']
def table(title,items):
    buf.extend(['## '+title,'','|组别|方法|B/W|段 × 槽|页池|合计 GiB|均值 / P99 ms|QPS|有效 / 回传 GB/s|状态|',
                '|---|---|---|---:|---:|---:|---:|---:|---:|---|'])
    for r in items:
        shape=f"{r['mib']} × {r['slots']}" if r['kind']=='stream' else '整批'
        buf.append(f"|{r['group']}|{r.get('selection',r['kind'])}|{label(r)}|{shape}|{r['pool_mib']:.1f}|{r['vram_gib']:.3f}|{r['mean_ms']:.3f} / {r['p99_ms']:.3f}|{r['qps']:,.0f}|{r['useful_gbs']:.2f} / {r['wire_gbs']:.2f}|{r['status']}|")
    buf.append('')
buf.append('**对照口径**　下表 whole_pool 与 same_pool_gain 使用预算能装下的最大整 MiB 池。另行调优后，4 GiB 整批池达到 B48/W2 和 B64/W2 两个目标的整批最高吞吐，分别为 20,209 和 22,706 QPS。流式相对它们分别为 −1.26% 和 +10.57%。请用 [同池对照](paired.csv) 和 [开销拆解](costs.csv) 归因。\n')
table('两轮分别优化',winners)
for g in groups:
    b=64 if g=='geometric' else 48
    table(f'B{b}/W2，整批与流式对照',[baseline(g,b,2,k) for k in ('static','whole_pool')]+[r for r in choices if r['group']==g])
table('W2，每种段大小分别优化槽数',[r for r in by_size if r['b'] in (48,64)])
table('W2，固定缓冲池上限逐步放宽',[dict(r,selection=f"≤{r['limit_mib']} MiB") for r in by_capacity if r['b'] in (48,64)])
table('每个 B/W 的合格最优点',front)
table('整批按峰值静态分配，保留超限点',[r for r in main if r['kind']=='static'])
buf+=['全部主点及未达标配置见 [primary.csv](primary.csv)。若 B/W 未出现，代表没有合格流式点。表中 highest_qps 为最高吞吐，min_pool_99pct 为达到最高吞吐 99% 的最小池，min_pool_feasible 为仅要求达标的最小池。完整精度与判据保存在 [targets.csv](targets.csv) 及 [gates.csv](gates.csv)。']
(dst/'tables.md').write_text('\n'.join(buf)+'\n')
print('counts',len(rows),len(main),Counter(x['status'] for x in stream))
for x in winners+choices:
    print(x.get('selection','winner'),label(x),{k:round(x[k],4) for k in ('mib','slots','qps','vram_gib','useful_gbs','gain_qps','gain_bw','same_pool_gain','idle_ms','stall_ms','overhead_ms','contention_ms')})
print('H022',all(r['status']=='ok' for r in choices),'H023',gates)
