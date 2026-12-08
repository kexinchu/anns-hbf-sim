import json
from pathlib import Path

p = Path(__file__).resolve().parent
s = json.loads((p / 'summary.json').read_text())
a = json.loads((p / 'audit.json').read_text())
g = json.loads((p / 'baseline_gate.json').read_text())
n = json.loads((p / 'navigation_audit.json').read_text())
lines = [
    '# 单查询并发页读取：A6000 + 本地 HBF 模拟器完整搜索', '',
    '本次使用后续 v8 已修正的并发实现，隔离到 v9 重跑。下面的整体延迟来自用户本地 `anns-hbf-sim` 中 HBXim HBF/HBM 设备模型的事件完成时钟；距离评分和候选合并由 A6000 实际执行，结果在线驱动下一轮搜索。没有用轮次数乘固定延迟，也没有用模拟器自身运行耗时冒充查询延迟。', '',
    '## 先验收无预取基线', '',
    f'新跑 k=0 显存驻留完整搜索：40 查询平均 **{g["mean_native_ms"]:.3f} ms**，最慢查询的两次平均 **{g["max_native_ms"]:.3f} ms**，平均 recall@10 **{g["recall"]*100:.2f}%**。答案与读页数匹配此前 v8；预先规定的性能与质量门槛通过。随后统一 k0–4 的原生计时也保持正常。', '',
    '这与旧版约400ms不是相同执行方式：旧版按1+k小组等待；现在 k 只表示每个需求页额外选几页，不再限制全查询的并发读取。所有已知需求页进入共享队列，最多2048个页占用读取/写入/计算中的帧额度，GPU按1024页或尾批评分。', '',
    '## 结果', '',
    '10M T2I，200D FP32 内积，完整向量与64条邻接边共置；4KiB页含3节点；B=1，beam128，width64，40个历史查询。以下均为每查询平均值。所有配置的**集合平均** recall≥95%，不是每个查询都≥95%，也未插值到精确95%。', '',
    '| 每个需求页额外预取 k | recall@10 | 模拟整体延迟 ms | 实际读页数 | 非空读取轮次 | 实测距离核服务 ms | 显存驻留搜索 ms |',
    '|---:|---:|---:|---:|---:|---:|---:|',
]
for r in s:
    lines.append(f'| {r["k"]} | {r["recall"]*100:.2f}% | {r["latency_ms"]:.3f} | {r["pages"]:,.1f} | {r["rounds"]:.3f} | {r["score_ms"]:.3f} | {r["native_ms"]:.3f} |')
lines += ['',
    '“距离核服务”是完整动态模拟中每个实际评分批次的 CUDA-event 时间之和，含该核的数据读取、执行及事件测量影响，不是纯浮点算术时间。“显存驻留搜索”是另跑两次暖态全搜索的墙钟平均；其整波评分批次与模拟器的有限帧批次不同，不能把两列相减当成纯 HBF 成本。读取轮次包含初始种子页；本次没有零新页的中间导航步，数值也等于包含终止检查的导航调用次数。', '',
    '| k | 需求页数 | 额外实际读页数 | 候选合并服务 ms | 控制服务 ms | HBF在途时间并集 ms | HBF与GPU重叠 ms |',
    '|---:|---:|---:|---:|---:|---:|---:|',
]
for r in s:
    lines.append(f'| {r["k"]} | {r["demand_pages"]:,.1f} | {r["pages"]-r["demand_pages"]:,.1f} | {r["merge_ms"]:.3f} | {r["control_ms"]:.3f} | {r["HBF_outstanding_ms"]:.3f} | {r["overlap_ms"]:.3f} |')
lines += ['',
    '各时间列不是可相加的端到端分解：存在流水重叠和控制依赖。`GPU_busy_ps` 表示模拟器保留的GPU/控制资源时间，不是硬件SM利用率。预取页可能后续成为需求；上表“额外实际读页”只按首次发起时的身份分类，并不等于无用页。', '',
    '## 读算重叠对照', '',
    '预先指定查询112–119，保持搜索与资源配置一致，单独关闭读算重叠。两个端点各8次完整搜索，均与主实验答案、页数和轮次一致。该对照还会改变批次就绪/发起时机，是调度策略对照，不能当成精确可加的分解；每点仅单次模拟，微小差异不作稳定收益判断。', '',
    '| k | 启用重叠 ms | 关闭重叠 ms | 主实验记录的重叠区间 ms |',
    '|---:|---:|---:|---:|',
]
for r in a['overlap_control']:
    lines.append(f'| {r["k"]} | {r["overlap_enabled_ms"]:.3f} | {r["no_overlap_ms"]:.3f} | {r["enabled_overlap_interval_ms"]:.3f} |')
lines += ['', '## 如何解释', '',
    '页面关联使用图结构：每页出边指向的目标页计数，按频次排序取前32作为常驻目录。每个需求页独立选前k个未缓存、且不属于当前需求集合的目标页；各页选择后统一去重，不因其他页已选择同一页而补位。无需查询方向、centroid或未来搜索轨迹。目录ID及计数约640MB；k=0也保留相同分配，整个实验资源预算一致。', '',
    '此次机制同时提前读取和评分，额外页的节点会进入固定大小的候选前沿。因此更多读取不保证召回单调增加；它可能改变被保留、扩展的路径。', '',
    '| k | 比k0延迟更低的查询数 /40 | 轮次更少的查询数 /40 | 需求页更少的查询数 /40 |',
    '|---:|---:|---:|---:|',
]
for r in a['paired']:
    lines.append(f'| {r["k"]} | {r["latency_wins"]} | {r["fewer_rounds"]} | {r["fewer_demand_pages"]} |')
best = min(s, key=lambda r:r['latency_ms'])
lines += ['',
    f'在本次固定布局、图关联规则、搜索参数和模拟设备条件下，平均整体延迟最低的是 **k={best["k"]}**。这检验的是当前具体规则，不是“所有图预取都无效”的证明。尤其不能把少几轮直接解释成省下几倍sense latency：一轮本来可以有大量并发页，新增页也占队列、帧和计算服务。', '',
    '## 正确性与证据边界', '',
    f'- {a["simulator_rows"]} 次主模拟全部匹配新原生搜索的top10 IDs、recall、页数、需求页数和非空读取轮次；{a["native_rows"]} 条原生记录的重复结果一致。',
    f'- 独立CPU重建 {len(n["cases"])} 个完整搜索，验证图目录、每轮页集合、FP32评分/排序及终止条件；错误页负例被拒绝。',
    '- 计时结束后对40个查询重新执行10M全库FP32穷举评分并将top20用FP64重排，核对top10集合与使用的GT一致；见ground_truth_audit.json。GPU1进程监控未发现其他计算进程竞争，日志一并保存。',
    f'- q80/k0完整事件账本记录峰值 {a["ledger"]["peak_inflight_pages"]} 个在途HBF页；逐页校验read_issue→read_done→frame_ready→score_start→score_done，无提前评分或提前跨轮。重复读取、未就绪评分的负例均被拒绝。每次模拟内另有有限帧、唯一读取、HBF/HBM字节守恒及最终队列排空断言。',
    '- 主结果为现有HBXim设备级模型与真实CUDA的动态联合模拟，不是物理HBF硬件实测，也不是完整EventLab Host/64B协议路径。模型介质/队列/链路时间直接由已有设备模型产生；实际GPU数据在可见性事件后才参与评分，下一轮由当前计算结果决定。',
    '- 明确假设：3个HBF stack、20µs sense、每stack1024GB/s HBIO；其他几何、ECC、有限队列见PROTOCOL和源码快照。HBM模型4stack/16channel/8Gbps，8GiB、refresh关闭。均为继承v8的研究配置，未物理校准，不能据此断言真实系统必然达到该延迟。',
    '- A6000是GDDR6设备。背板数据放在其显存是功能模拟存储；模拟器管控数据何时可用，功能搬运不额外算作HBF服务。评分计时来自A6000，不能称作真实GPU-HBM-HBF整机计时。',
    '- 使用40个历史查询、固定beam128/width64；没有重新寻找各k恰好95%时的最优beam，没有扩大到其他数据集或其他布局。主模拟每查询/k一次，原生暖态计时两次。该实现为既有自定义页图搜索，不是官方CAGRA库的性能声明。', '',
    '## 复现文件', '',
    '- `PROTOCOL.md`：冻结条件与调参范围；`direct-tune-*.jsonl`：此前v8在查询48–51的调参记录，选择2048帧/1024页评分批次。',
    '- `native_all.jsonl`、`baseline.jsonl`、`baseline_gate.json`：新原生全搜索与基线验收。',
    '- `primary.jsonl`、`primary.log`、`no-overlap/`：200次主模拟及16次对照原始记录。',
    '- `hbxim-ledger-q80-k0-r0.jsonl`、`audit.json`、`navigation_audit.json`：事件与独立导航正确性证据。',
    '- `backend.cu`、`kernels.cuh`、`cosim_hbxim.cpp`、`model-source/`：实际使用的实现与模型源码；原始共享模拟器未修改。',
    '- `summary.csv`、`summary.json`、`analyze.py`、`render_report.py`：可重建的统计与报告。',
    '',
]
(p/'REPORT.md').write_text('\n'.join(lines))
