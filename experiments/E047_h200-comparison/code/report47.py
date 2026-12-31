"""Derive the tabular part of the local report from the verified per-point ledger."""
from record import *
import csv
def rows(name):
    with (E/'analysis/main'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def mapr(name):return {r['method']:r for r in rows(name)}
names={'strong':'SPANN 优化版（另列）','spann':'原始 SPANN','bang':'BANG','ivf':'IVF–RaBitQ 固定 Top-256','fusion':'FusionANNS 停排','rummy':'RUMMY-style'}
def t(r):
    return '| '+' | '.join([names[r['method']],r['B']+'/'+r['W'],f"{100*float(r['recall']):.3f}%",f"{float(r['vram_GiB']):.3f}",f"{float(r['qps']):,.0f}",*[f'{float(r[k]):,.3f}' for k in ['mean_ms','p99_ms']],*[f'{float(r[k]):,.2f}' for k in ['useful_GBs','wire_GBs']],*[f'{float(r[k]):.2f}%' for k in ['any_pct','channel_pct']]])+' |'
def table(rows):
    return '\n'.join(['| 方法 | B/W | Recall@10 | GiB | QPS | 平均 ms | P99 ms | 有效 GB/s | 回传 GB/s | 供数占比 | 平均通道占用 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',*map(t,rows)])
b=mapr('best');s=b['spann'];i=b['ivf'];f=b['fusion'];v=b['bang'];x=mapr('b64w2')['spann'];old=mapr('b4w1')['spann'];a=rows('strong')[0]
def val(r,k):return float(r[k])
def active(r):return val(r,'wire_GBs')/val(r,'any_pct')/10
def gain(r,q,key):return val(r,key)/val(q,key)
c=rows('coverage')
def count(k):return sum(int(r[k]) for r in c)
def point(r):return f"B{r['B']}/W{r['W']}"
env=rows('latency_budget')
four=max([r for r in env if int(r['limit_ms'])==4],key=lambda r:val(r,'qps'))
p=E/'README.md';base=p.read_text().split('\n## Results\n')[0]
report=f"""
## Results

共 {count('shapes')} 个方法与批大小组合，{count('configs')} 个 B/W 点。{count('pass')} 个达到 10 ms 目标，{count('latency')} 个平均响应超标，{count('vram')} 个超过显存，{count('window')} 个在途窗口超过单遍批数。后两类不填虚构的时延和吞吐。

### 平均不超过 10 ms 时的最优点

{table([*rows('best'),a])}

[主表](analysis/main/best.csv) · [优化版](analysis/main/strong.csv) · [批次和在途数扫描](figures/sweep.pdf) · [延迟预算曲线](figures/latency.pdf) · [完整批与尾批](analysis/main/tails.csv)

![同配置对照](figures/comparison.png)

### 移除平均延迟上限，保留 7 GiB

{table(rows('unconstrained'))}

[不设时延上限的明细](analysis/main/unconstrained.csv) · [同 B4/W1](analysis/main/b4w1.csv) · [同 B64/W2](analysis/main/b64w2.csv)。无时限 B1024/W1 只观测一批。W 越大不保证收益越大，RUMMY 在 B16 从 W2 到 W8 的吞吐增益不足 0.1%。

## Analysis

1. **延迟预算会改变排序。** 平均 10 ms 下，{names[next(iter(b))]} 的入选点吞吐最高。把预算收紧到 4 ms，五法中最佳变为{names[four['method']]} {point(four)} 的 {val(four,'qps'):,.0f} QPS。单列的优化版 B64/W2 平均 3.196 ms。BANG B448/W1 三批分别耗时 9.757、10.061、4.628 ms，最后一批只有 128 个查询。两个整批均值 9.909 ms，三次标定的整批均值中一次超标。此点只有三个独立批次观测，P99 就是最慢批。不能声称稳定服务或 P99 ≤ 10 ms。
2. **原始 SPANN 的供数时间受并发影响。** B4/W1 为 {val(old,'qps'):,.0f} QPS、{val(old,'useful_GBs'):.1f} GB/s 和 {val(old,'any_pct'):.2f}%。{point(s)} 为 {val(s,'qps'):,.0f} QPS、{val(s,'useful_GBs'):.1f} GB/s 和 {val(s,'any_pct'):.2f}%。供数时间增加 {val(s,'any_pct')-val(old,'any_pct'):.2f} 个百分点。实际发送期间的回传速率分别为 {active(old):.3f} 和 {active(s):.3f} TB/s。增大批次主要减少供数间隙。B84/W2 可以放下，B85/W2 超出 7 GiB。
3. **同 B64/W2 再比较两个 SPANN。** 原始版 {val(x,'qps'):,.0f} QPS、{val(x,'mean_ms'):.3f} ms、{val(x,'useful_GBs'):.1f} GB/s、{val(x,'any_pct'):.2f}%。优化版的吞吐高 {(gain(a,x,'qps')-1)*100:.1f}%，其每查询参与评分的独立向量字节也多 {(gain(a,x,'useful_Bq')-1)*100:.1f}%。这两项共同带来 {gain(a,x,'useful_GBs'):.2f} 倍有效带宽。对比原始版独立选优点，优化版 QPS 为 {gain(a,s,'qps'):.3f} 倍。原有 B4/W1 4060 的 1,794 QPS 不能用来计算软件加速比。
4. **有效 GB/s 和 QPS 的差异来自工作量。** BANG 每查询只用 {val(v,'useful_Bq')/1e3:.1f} kB 独立全向量，约 {val(v,'rounds_batch'):.1f} 轮短请求。RUMMY 约 282 MB，虽然超过 1 TB/s，但仍是五者中 QPS 最低。IVF 和停排的冷码都要取回，使用完整向量的数量不同。两者入选点的全向量有效 GB/s 分别为 {val(i,'useful_GBs'):.2f}、{val(f,'useful_GBs'):.2f}，实际页流量为 {val(i,'wire_GBs'):.2f}、{val(f,'wire_GBs'):.2f} GB/s。GPU 应用与控制的串行阶段占 {val(i,'gpu_and_control_pct'):.1f}%、{val(f,'gpu_and_control_pct'):.1f}%。这个比例不代表 GPU SM 占用。详见[回传分解](analysis/main/delivery.csv)。
5. **不确定性。** BANG B448/W1 的三次结果是 40,630–49,751 QPS，均以相同的 1,024 条查询计。原始 SPANN 对 B48–160 的八个重点宽度做了固定核配对重测，见[替换前的结果](analysis/main/initial_pairs.csv)和[两组计时](analysis/main/paired.csv)。B80/W2 与 B84/W2 只差 0.73%，两个分组的赢家互换。用 [Nsight 样本分离控制时间](analysis/main/paired_profile.csv)时，两者分别为 27,432 与 27,641 QPS，有效带宽 925 与 927 GB/s。因此建议将 B80–84 视作相近，是否稳定超过 1 TB/s 取决于计费假设。其他形状的重复数不同。批次计时分布、成本外推、固定候选、运行时内存碎片和收尾效应都会影响排名。小幅落差不能直接解释为算法优劣。

6. **尾批影响。** IVF 固定 Top-256 在 B120/W1 的八个整批均值为 10.069 ms，64 条尾批为 5.836 ms。全程按查询加权后为 9.804 ms。若额外要求完整批平均也在 10 ms 内，B112/W1 在本轮为 11,560 QPS、全程 9.492 ms。Fusion B112/W1 平均 10.119 ms 未达标。

## Conclusion

H066 在本次离散网格和固定查询下{'被否决' if next(iter(b))!='spann' else '得到支持'}，H067 {'被否决' if abs(val(s,'any_pct')-val(old,'any_pct'))>10 else '得到支持'}。跨算法应在相同质量和响应预算下比较吞吐，并分开报告每查询工作量、实际回传量和供数时间。G3 维持 HOLD。本次未调整系统设计。

## Verification

[独立复核报告](verification/review.md)和[运行记录](verification/run.log)。E039 两遍重新重放，E047 逐点容量、费用、答案、选择和传数时钟由独立脚本复算。五个最优点均有完整的协议时钟交叉验证，详见 [BANG 及代表性样本](results/cross-001/raw/console.log)、[SPANN](results/validate-pair-001/raw/console.log)、[IVF 与停排](results/validate-ivfedge-001/raw/console.log)、[RUMMY](results/validate-rummy-001/raw/console.log)。

## Next steps

当前结论限于冻结的单遍闭环重放。若用于持续服务结论，需要更长独立查询流、实际到达与攒批等待、在线路由召回及目标 GPU 校准。未将维护测试混入本次只读结果。
"""
p.write_text(base.rstrip()+'\n'+report)
