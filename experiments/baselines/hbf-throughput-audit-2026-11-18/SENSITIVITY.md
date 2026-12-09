# 新增 HNSW 配对敏感性：完整18组

2026-11-18；CPU replay 在 cloudsys01 运行。`replay_attribution.py` 与 `summarize_replay.py`、源冻结、逐run结果、日志、完整性检查保存在 `remote_replay/`。修正前尝试见 [INVALID_RUNS.md](INVALID_RUNS.md)。这不是新增GPU/HBF硬件测量。

冻结 Gorder ordinary、dispatch_microbatch_max32、24k offered QPS，validation选择的policy不变；32 active、16 MiB增量池，默认256banks、2slots、2.72us sense、16个24GB/s服务队列、32page credits/channel。每seed用527 warmup、2×527 measured arrivals；两个配对种子20261119/20261120。旧主报告是4个measured cycles，不能把两次报告p99的差异当作改进。

九个分支×两个种子共18行完成；每seed1054 measured arrivals；所有逐run SHA、冻结源 SHA、严格分支不变量均通过。strict 不允许下一冷sense与同bank未完成读的传输重叠，并检查任何bank-hit transfer也不与新sense相交。这是保守时序模型，不是已确认产品规范。旧overlap分支允许有空slot时前页输出与下一sense重叠。

|分支|两个seed p99均值，ms|完成kQPS均值|测量窗口平均bank sense busy|测量窗口最忙bank busy的seed均值|全程平均exact batch|
|---|---:|---:|---:|---:|---:|
|冻结普通基线|2.188|23.568|20.22%|21.72%|22.27|
|strict prior-read-done|2.285|23.601|20.22%|21.65%|22.24|
|sense时间÷4|2.052|23.568|5.06%|5.43%|22.33|
|sense时间×4|43.908|14.606|50.12%|54.09%|13.65|
|输出带宽×4|2.195|23.602|20.23%|21.71%|22.27|
|模型GPU服务时间÷2|0.825|23.478|18.75%|20.07%|11.33|
|bank slots 2→8|2.199|23.579|20.23%|21.67%|22.28|
|增量cache池16→32MiB|1.962|23.546|17.77%|19.05%|22.35|
|page credits/channel 32→8|2.305|23.579|20.21%|21.65%|22.23|

p99列是两个seed分位数的均值，不是合并样本p99、CI或生产尾延迟估计。所有run完整drain后统计响应。只有sense×4分支在两个seed均被既定有限窗口规则标为overload；其余是“该有限窗口无过载证据”，不是稳态证明。QPS由窗口内完成计数得到，正常分支受输入率与窗口边界限制；更快GPU的完成数略低不表示容量退化。

**支持的判断。** 在这个2.72us参数点和冻结策略下，增加输出带宽/slot没有明显的响应收益；缩短sense有小幅收益，增加cache和降低GPU服务成本对响应更敏感。窗口最忙bank约22%，不能把此run解释为所有bank供给耗尽；但其低均值不否定依赖关键路径的sense延迟。把sense增至10.88us会同时改变就绪时序、batch和积压，说明较慢sense可通过依赖/合批耦合破坏服务，即使平均bank busy仍非100%。

**不支持的判断。** 这些不是重调后强基线、最大稳定QPS、可加法的瓶颈百分比，也不是硬件改造净收益。sense/link/GPU/slots/cache分支改变资源；其中32MiB cache比基线多16MiB，8slots也增加设备容量。strict和credits改变时序/准入合同。不能把资源反事实直接当同预算设计。

GPU服务变快后batch反而变小，因为在固定到达负载下更快消费ready工作；因此大batch也不是普遍目标。前面no-HBF闭环witness与这里GPU÷2的结果共同要求观察完成延迟、积压和单位有效工作成本，不能单看batch或busy。

本轮没有保存完整时间分辨的ready队列/空闲原因，也没有重跑原生GPU反馈；它加强的是固定模型的敏感性判断，不能给物理系统四因素作唯一因果分解。控制器必要性仍无证据。
