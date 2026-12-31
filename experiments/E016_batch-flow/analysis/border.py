"""Write per-query weighted tables, with both series and their controls."""
from pathlib import Path
from collections import Counter
import csv
import sys
import numpy as np
e=Path(__file__).resolve().parents[1]
def read(phase,name):
    with (e/f'results/{phase}/raw/{name}.csv').open() as f:
        return [{k:v if k in ('method','kind','status') else float(v) for k,v in r.items()} for r in csv.DictReader(f)]
def table(name,rows):
    with (e/'analysis'/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
main=read('flow-001','policies')
rows=read('edge-flow-001','policies')
stats=read('edge-flow-001','stages')
assert len(rows)==135 and len(stats)==18
assert all(z['recall']==19470/20480 for z in main+rows)
labels={'serial':'整批串行','prefetch':'跨批预取','early':'分组路由即发页','delay':'同分组延迟发页','oracle':'准入即知地址','half_score':'精排时间减半'}
status={'ok':'达标','mean':'延迟超限','memory':'显存超限','memory+mean':'两者超限'}
prims=list(labels)[:3]
def pick(kind,b,w,allrows=rows):
    return next(x for x in allrows if x['kind']==kind and x['b']==b and x['w']==w)
def st(b,s):
    return next(x for x in stats if x['b']==b and x['split']==s)
def best(m,z=rows,field='qps',strict=False):
    return max([x for x in z if x['method']==m and x['status']=='ok' and (not strict or max(x['mean0'],x['mean1'])<=10)],key=lambda x:x[field])
def desc(r):
    return f"|{labels[r['method']]}|{r['b']:.0f}|{r['w']:.0f}|{r['vram_gib']:.2f}|{r['qps']:.0f}|{r['mean_ms']:.3f}|{r['p99_ms']:.3f}|{r['wire_gbs']:.2f}|{r['useful_gbs']:.2f}|{r['exposed_ms']*1000:.1f}|{status[r['status']]}|"
header=['|方法|B|W|GiB|QPS|平均 ms|P99 ms|回传 GB/s|有效 GB/s|暴露 µs/批|约束|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
t=['# 从 10 ms 边界复查最优点','','每遍 1,024 条查询，末批按实际剩余数量执行，延迟均按查询数加权。所有点使用相同冻结输出。W 为在途批数。有效带宽分子按每批不同 ID 各计 1 KiB。所有数值均依赖 3,000 GB/s 独立接收假设。','','## 加密组的最优达标点','','前三行为主对照，后三行为归因诊断。','','']+header
for m in labels:
    r=best(m)
    t.append(desc(r));print(t[-1])
    print('pass',[(f,round(r[f],4)) for f in ('qps0','qps1','mean0','mean1','gpu_ms','gpu_ceiling_qps','idle_pct')])
    print('strict and bandwidth',[(int(z['b']),int(z['w']),round(z['qps']),round(z['useful_gbs'],2)) for z in (best(m,strict=True),best(m,field='useful_gbs'))])
t+=['','## 两遍稳定性','','相同查询和顺序，按遍分别排空。只在合并结果达标的配置中选吞吐最高者，再列其两遍数值。','','|方法|B/W|首遍 QPS|复遍 QPS|首遍平均 ms|复遍平均 ms|两遍均达标的最优 B/W|','|---|---|---:|---:|---:|---:|---|']
for m in prims:
    x,y=best(m),best(m,strict=True)
    t.append(f"|{labels[m]}|{x['b']:.0f}/{x['w']:.0f}|{x['qps0']:.0f}|{x['qps1']:.0f}|{x['mean0']:.3f}|{x['mean1']:.3f}|{y['b']:.0f}/{y['w']:.0f}|")
t+=['','## 同工作量下的提前发布','','按批计时，单位 µs。两组发页的等待节省相对使用相同页序和相同计算的延迟提交。其他差额相对一次路由的整批串行。负的净节省代表变慢。','','|B|首发提前|最终发布推迟|节省等待|额外计算与控制|联合净节省|','|---:|---:|---:|---:|---:|---:|']
for b in sorted(set(x['b'] for x in stats)):
    a,h=st(b,0),st(b,1)
    i,j,k=[pick(m,b,1) for m in ('bulk','early','delay')]
    net=i['gpu_ms']+i['exposed_ms']-j['gpu_ms']-j['exposed_ms']
    t.append(f"|{int(b)}|{1000*(a['first_ms']-h['first_ms']):.1f}|{1000*(h['last_ms']-a['last_ms']):.1f}|{1000*(k['exposed_ms']-j['exposed_ms']):.1f}|{1000*(j['gpu_ms']-i['gpu_ms']):.1f}|{1000*net:.1f}|")
    print(t[-1])
t+=['','## 同配置跨轮变化','','两档重复锚点用于识别计时漂移。','','|方法|B/W|等比 QPS|加密 QPS|变化|','|---|---|---:|---:|---:|']
for b in (16,32):
    for method,w in [('bulk',1),('bulk',2),('early',1),('early',2)]:
        x,y=pick(method,b,w,main),pick(method,b,w)
        t.append(f"|{labels[x['method']]}|{b}/{w}|{x['qps']:.0f}|{y['qps']:.0f}|{100*(y['qps']/x['qps']-1):+.2f}%|")
t+=['','## 加密组全部主配置','','显存超限数据代表假设足够内存时的推算。更多对照见 [加密原表](../results/edge-flow-001/raw/policies.csv) 和 [等比扫描](grid.md)。','']+header
t.extend(desc(x) for x in rows if x['method'] in prims)
(e/'analysis/border.md').write_text('\n'.join(t)+'\n')
allpoints=[dict(sweep=label,**x) for label,dat in [('geometric',main),('boundary',rows)] for x in dat if x['method'] in prims]
table('primary.csv',allpoints)
print(Counter(x['status'] for x in allpoints))

# An unsplit interval excludes any wait to enter the controller. A split
# interval may contain idle release gaps so it is not mixed into this metric.
groups=[]
for tag,run,dat in [('geometric','flow-001',main),('boundary','edge-flow-001',rows)]:
    with np.load(e/'results'/run/'raw/timelines.npz') as seq:
        for r in dat:
            if r['kind']!='bulk': continue
            b,w=int(r['b']),int(r['w'])
            timeline=seq[f'bulk_b{b}_w{w}']
            duty=(timeline[:,:,5]-timeline[:,:,4]).sum()/timeline[:,-1,7].sum()
            busy=r['wire_gbs']/duty
            efficiency=r['useful_gbs']/r['wire_gbs']
            assert 0<duty<=1 and busy<=3000 and np.isclose(busy*duty*efficiency,r['useful_gbs'])
            groups.append(dict(sweep=tag,b=b,w=w,status=r['status'],active_gbs=busy,media_fraction=duty,
                               useful_fraction=efficiency,e2e_wire_gbs=r['wire_gbs'],e2e_useful_gbs=r['useful_gbs']))
table('busy.csv',groups)
