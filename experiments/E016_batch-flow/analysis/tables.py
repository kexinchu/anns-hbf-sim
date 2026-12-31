"""Retain misses, per-pass data and matched counterfactuals at fixed batch/occupancy."""
import csv
from collections import Counter
from pathlib import Path
e=Path(__file__).resolve().parents[1]
def load(name):
    with (e/'results/flow-001/raw'/name).open() as f:
        return [{k:v if k in ('method','kind','status') else float(v) for k,v in r.items()} for r in csv.DictReader(f)]
z=load('policies.csv'); stages=load('stages.csv')
assert len(z)==264 and len(stages)==13
primary=[r for r in z if r['kind'] in ('bulk','early')]
assert len(primary)==104 and all(r['recall']==19470/20480 for r in z)
def pick(kind,b,w):
    return next(r for r in z if r['kind']==kind and r['b']==b and r['w']==w)
def phase(b,split): return next(r for r in stages if r['b']==b and r['split']==split)
def best(m,field='qps',both=False):
    return max([r for r in z if r['method']==m and r['status']=='ok' and (not both or max(r['mean0'],r['mean1'])<=10)],key=lambda r:r[field])
names={'serial':'整批串行','prefetch':'跨批预取','early':'分组路由即发页','delay':'分组完成后统一发','oracle':'准入即知全部地址','half_score':'整批精排耗时减半'}
t=['# 3 TB/s 接收下的批大小与并发扫描','','固定查询与有序结果，Recall@10 95.068%。所有速度均为 GPU 分段实测配合 HBF 重放。延迟为闭环准入至 Top-10 完成，所有均值均含每遍起止。W>1 每批另计 10 µs。','','## 以 7 GiB 和 10 ms 为约束的各自最高 QPS','','前三行为主对照，后三行仅作归因分析。两遍重复同一批查询。','','|方法|B|W|GiB|QPS|第 1 遍|第 2 遍|平均 ms|P99 ms|回传 GB/s|有效 GB/s|暴露 µs/批|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for m,l in names.items():
    r=best(m)
    t.append(f"|{l}|{r['b']:.0f}|{r['w']:.0f}|{r['vram_gib']:.2f}|{r['qps']:.0f}|{r['qps0']:.0f}|{r['qps1']:.0f}|{r['mean_ms']:.3f}|{r['p99_ms']:.3f}|{r['wire_gbs']:.2f}|{r['useful_gbs']:.2f}|{r['exposed_ms']*1000:.2f}|")
    print(t[-1])
    for k in ['useful_gbs','qps']:
        x=best(m,k,k=='qps')
        print(k,'both' if k=='qps' else 'max',x['b'],x['w'],round(x[k],2))
print(Counter(r['status'] for r in primary))
t+=['','## 分组发布收益与代价','','W1 对照固定两组及组内页序。推迟至后一组路由完成才发页，保留两次提交和两个门铃的费用。等待节省按延迟发出减即时发出计算。开销按分组发布减原生整批计算，含路由、位图、门铃、通知和精排时间变化。净节省按原生整批总时长减分组即发总时长计算，含两种页序的介质差别。单位均为 µs/批。','','|B|首发提前|最后一组推迟|相同页序等待节省|计算与控制开销|净节省|','|---:|---:|---:|---:|---:|---:|']
for b in [2,4,8,16,32,64]:
    a,h=phase(b,0),phase(b,1)
    i,j,k=[pick(m,b,1) for m in ('bulk','early','delay')]
    t.append(f"|{b}|{1000*(a['first_ms']-h['first_ms']):.1f}|{1000*(h['last_ms']-a['last_ms']):.1f}|{1000*(k['exposed_ms']-j['exposed_ms']):.1f}|{1000*(j['gpu_ms']-i['gpu_ms']):.1f}|{1000*(i['mean_ms']-j['mean_ms']):.1f}|")
    print(t[-1])
t+=['','## 全部 104 个主配置','','超限项保留模型推算值。显存超预算时不具备执行条件。完整 264 档含归因对照，见 [逐点 CSV](../results/flow-001/raw/policies.csv)。有效字节为每批实际不同 ID 数乘以 1 KiB。','','|方式|B|W|GiB|平均 ms|P99 ms|QPS|有效 GB/s|回传 GB/s|约束|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
for r in primary:
    ok={'ok':'达标','mean':'延迟','memory':'显存','memory+mean':'两者超限'}[r['status']]
    t.append(f"|{names[r['method']]}|{r['b']:.0f}|{r['w']:.0f}|{r['vram_gib']:.2f}|{r['mean_ms']:.3f}|{r['p99_ms']:.3f}|{r['qps']:.0f}|{r['useful_gbs']:.2f}|{r['wire_gbs']:.2f}|{ok}|")
(e/'analysis/grid.md').write_text('\n'.join(t)+'\n')
