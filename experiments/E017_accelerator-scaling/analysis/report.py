"""Write the paired H200 tables from unmodified registered results."""
import csv,sys
from collections import Counter
from pathlib import Path
import numpy as np
e=Path(__file__).resolve().parents[1]
dst=e/'analysis'
preview=len(sys.argv)>1
if preview:dst=Path(sys.argv[1])
def read(name):
    with (e/'results'/name/'raw/policies.csv').open() as f:
        return [{k:(v if k in ('group','mode','method','status') else int(v) if k in ('b','w') else float(v)) for k,v in r.items()} for r in csv.DictReader(f)]
def save(name,rows):
    with (dst/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
old=read('sweep-001')
run='sweep-001' if preview else 'ticks-001'
new=read(run)
tlines=np.load(e/'results'/run/'raw/timelines.npz')
def ident(r):return r['group'],r['method'],r['b'],r['w']
base={(ident(r),r['mode']):r for r in old}
curr={(ident(r),r['mode']):r for r in new}
main=[r.copy() for r in new if r['mode']=='main']
assert len(main)==158 and len(set(map(ident,main)))==158
for r in main:
    key=ident(r)
    g,m,b,w=key
    arr=tlines[f'{g}_{m}_b{b}_w{w}']
    latency=arr[:,:,7]-arr[:,:,0]
    weights=np.minimum(1024-np.arange(0,1024,b),b)
    lat=np.repeat(latency,weights,axis=1)
    assert lat.shape==(2,1024) and abs(lat.mean()-r['mean_ms'])<1.e-9
    r['archive_p99_ms']=r.pop('p99_ms')
    r['query_p99_ms']=np.percentile(lat,99)
    r['write_duty_pct']=r['wire_gbs']/30
    r['wire_when_serving']=100*r['wire_gbs']/r['media_pct']
    r['useful_share_pct']=100*r['useful_gbs']/r['wire_gbs']
    assert r['wire_when_serving']<=3000.0001
    assert r['recall']==19470/20480
    assert (r['vram_gib']<=7 and lat.mean()<=10)==(r['status']=='ok')
    for field in ('qps','mean_ms','status'):r['e016_'+field]=base[key,'legacy'][field]
    r['conservative_qps']=base[key,'main']['qps']
    for k in ['oracle','no_media','independent','host_half','device_half','serial_mix','compute_only','mem_only','slow_hbm','delay']:
        source=base if k in ['no_media','independent'] else curr
        r[k+'_qps']=source.get((key,k),{}).get('qps',None)
    # Same trace, no bandwidth cost in a W1 run where pages precede score.
    if w==1:assert abs(r['qps']-r['conservative_qps'])<1.e-5
    for k in ('pages_q','distinct_q','records_q','vram_gib','recall'):
        assert r[k]==base[key,'legacy'][k]
    if m=='early':
        ref=curr[(g,('serial' if w==1 else 'prefetch'),b,w),'main']
        assert all(ref[k]==r[k] for k in ('pages_q','distinct_q','records_q','recall'))
save('primary.csv',main)
methods=['serial','prefetch','early']
groups=['geometric','boundary']
labels=['整批串行','跨批预取','分组路由即发页']
def best(g,m,rows=main,metric='qps'):
    return max((r for r in rows if r['group']==g and r['status']=='ok' and r['method']==m and r['mode']=='main'),key=lambda r:r[metric])
win=[best(g,m) for g in groups for m in methods]
save('best.csv',win)
gates=[]
for runid,rows in [('sweep-001',old),(run,new)]:
    for g in groups:
        a,b,c=[best(g,m,rows)['qps'] for m in methods]
        gates.append(dict(run=runid,group=g,serial=a,prefetch=b,early=c,H020_pct=100*(b/a-1),H021_pct=100*(c/b-1),H020_pass=b>=a*1.1,H021_pass=c>=b*1.05))
save('gates.csv',gates)
buf=[]
p=buf.append
p('# H200 级 GPU 的条件重放\n')
p('LAION 30M · SPANN p35 单副本 · 两遍同一组 1,024 条查询 · Recall@10 95.0684% · 7 GiB · 准入到返回的平均延迟 ≤10 ms。主表逐查询计算 P99。带宽为十进制 GB/s，分母均为总墙钟。\n')
p('## 按两组原始计时分别优化\n')
for g,title in zip(groups,['等比轮','边界轮']):
    p('### '+title+'\n')
    p('|策略|B × W|GiB|两遍 QPS|合计 QPS|平均 / P99 ms|有效 / 回传 GB/s|页/查询|')
    p('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m,label in zip(methods,labels):
        r=best(g,m)
        p(f"|{label}|{r['b']} × {r['w']}|{r['vram_gib']:.3f}|{r['qps0']:,.0f} / {r['qps1']:,.0f}|{r['qps']:,.0f}|{r['mean_ms']:.3f} / {r['query_p99_ms']:.3f}|{r['useful_gbs']:.1f} / {r['wire_gbs']:.1f}|{r['pages_q']:,.0f}|")
        assert best(g,m,metric='useful_gbs')['useful_gbs']>=r['useful_gbs']
    p('')
p('## 事先登记的判断\n')
p('|写入竞争模型|轮次|跨批相对串行 ≥10%|分组相对跨批 ≥5%|')
p('|---|---|---:|---:|')
for h in gates:
    p('|{}|{}|{:+.2f}%|{:+.2f}%|'.format('持续预留' if h['run']=='sweep-001' else '逐页计费',h['group'],h['H020_pct'],h['H021_pct']))
p('\n两轮各自择优，须两轮均过线。重叠 B 的计时来自不同时间采样，不能把跨轮差异全部归因于算法。\n')
p('## 最优点墙钟拆解\n')
p('|轮次与策略|核外余量和窗口|其他设备核|无竞争时距离核|写入竞争增时|显式空等|每批直接等页 µs|')
p('|---|---:|---:|---:|---:|---:|---:|')
for r in win:
    p('|{} {}|'.format(r['group'],labels[methods.index(r['method'])])+'|'.join(f"{r[k+'_pct']:.2f}%" for k in ['residual','other_gpu','core_free','contention','idle'])+f"|{r['exposed_ms']*1000:.2f}|")
p('\n分量相加等于观测的模拟墙钟。每个在途批自己的延迟还会包含其他批使用 GPU 的时间，不能直接与这五项的每批均摊相加。核外余量包含启动、同步、主机整理、拷贝与估计误差。\n')
p('## 固定各自最优 B 与 W，仅更改一个机制的 QPS\n')
for keys in [['qps','oracle_qps','independent_qps','no_media_qps','device_half_qps','host_half_qps'],['conservative_qps','compute_only_qps','serial_mix_qps','mem_only_qps','slow_hbm_qps','delay_qps']]:
    p('|轮次与策略|'+'|'.join(keys)+'|')
    p('|---|'+'---:|'*len(keys))
    for r in win:
        p('|{} {}|'.format(r['group'],labels[methods.index(r['method'])])+'|'.join(f'{r[k]:,.0f}' if r[k] else '—' for k in keys)+'|')
    p('')
p('各情景含义见 [README](../README.md)。独立接收和介质瞬时来自首轮，两者无写入竞争，无须逐页更新。所有诊断复用同一工作量。\n')
p('## 全部点与超限原因\n')
p('下表对每个 B 和 W 显示 QPS。粗体为达标，M 表示超过 7 GiB，L 表示超过 10 ms。完整精度、每批时钟和独立反事实见 [primary.csv](primary.csv)、[主时序](../results/ticks-001/raw/timelines.npz) 和 [全部模型](../results/ticks-001/raw/policies.csv)。\n')
for g in groups:
    counts=Counter(r['status'] for r in main if r['group']==g)
    p(f"### {g}，达标 {counts['ok']}/{sum(counts.values())}\n")
    windows=sorted({r['w'] for r in main if r['group']==g})
    p('|发页策略|B|'+'|'.join(f'W{w}' for w in windows)+'|')
    p('|---|---:|'+'---:|'*len(windows))
    for isearly in (False,True):
        seq=[r for r in main if r['group']==g and (r['method']=='early')==isearly]
        for b in sorted({r['b'] for r in seq}):
            cells=[]
            for r in sorted([r for r in seq if r['b']==b],key=lambda r:r['w']):
                cost=f"{r['qps']:,.0f}"
                cells.append('**'+cost+'**' if r['status']=='ok' else cost+' '+('M' if 'memory' in r['status'] else '')+('L' if 'mean' in r['status'] else ''))
            p('|{}|{}|'.format('分组' if isearly else '整批 W1，跨批 W≥2',b)+'|'.join(cells)+'|')
    p('')
(dst/'tables.md').write_text('\n'.join(buf)+'\n')
print(Counter(r['status'] for r in main))
print((dst/'tables.md').read_text().split('## 全部点')[0])
