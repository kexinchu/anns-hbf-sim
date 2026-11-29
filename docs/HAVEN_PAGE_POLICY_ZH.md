# 页面提交策略的显式模型边界

旧随机流的排空效应见 RANDOM_WINDOW_LONG_ZH.md；该实验的命令窗口、到达方式、计时、service-v2/payload-v3 和 5% 判据未改变。本文是另一层的 ANNS 页面提交机制检查，不能用它改写旧随机流的失败或解释全部漂移。

当前严格 FIFO 在队首任务持有两个 frame 时停止提交，即使后续任务有空 frame。这个行为是本模拟夹具的调度选择，并非已证实的 HAVEN 或 OCP 要求。已有独立区间积分表明这种状态确实发生，但尚不足以判定真实硬件调度。

新增可选 `HAVEN_PAGE_POLICY=eligible-fifo-v1`，仅适用于 `mac32-stream-frames2-v1`。按等待队列顺序选择首个仍有空 frame 的任务页面。每任务页序不变，frame 仍是 2，QD、MAC、sorter、链路资源及归还时点不变；没有额外预取或额外 frame。未设置环境变量时完全保留原默认 FIFO。

独立参考机从已观察的媒体完成、候选所需页和资源生命周期重建合法提交与计算顺序。它显式接收策略，不能从被测输出猜测。eligible 策略不允许在 QD 有余量且任一等待任务可提交时出现正时长空闲。它仍不是独立媒体时延预测器。

验证输入直接复用冻结 cache-concurrency-v1 的 24 个案例，含三种布局、冷热、驻留/周转及两种资源设置。原策略 stdout/stderr 必须逐字节匹配归档；新策略须通过独立完整链路 oracle，全部结果匹配原策略。旧实现作为真实错误策略对照，必须被 eligible oracle 在确有绕过机会的案例上拒绝。另检查跨任务完成/归还篡改、未知策略和不兼容模式。

## 原始来源复核

- [OCP v0.7 §5.1.2.2，印刷页32](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/) 明确 SG2 raw 为128 GB/s/module，system 为94 GB/s/module，最多16模块。不能将二者当成同一口径；94×16=1504 与表4的1536差异仍未解决，也没有据此为额外16B重复计费背书。
- [HAVEN v1 §3.2](https://arxiv.org/html/2603.01175v1) 使用8-Hi、30W/stack和460GB/s/stack接口上限假设。功耗受限的阵列带宽与接口上限不是同一个量。本文调度变体不是论文已证实实现。

验证数据全部仅用于验证，没有拟合或改变模型时序。没有报告反事实策略的性能收益；这项功能差分不等于外部曲线校准，更不等于真实 HBF/OCP 合规认证。`hardware_calibrated=false`、`paper_curve_reproduced=false`、`performance_ready=false`。

## 后续 CHECK 执行成本与完整验证

`calibration/haven-page-check-v2` 中，当前顺序比对 CHECK 已完成全部 24 组，完整 stdout/stderr 与索引构建一致，51 项负向检查、12 组错误策略拒绝通过。CHECK 的 stage 校验改用有序合并，仍在每次调用检查全部来源 ID、stage、身份及指针；没有跳过验证或改变设备执行顺序。九项真实代码变异、多通道、reset/迟到包及两个 top-100 重放也通过。

主机预算显式为每进程 1800 秒，模拟判据与参数不变。旧 CHECK 正在执行完整对照，归档仅含标为 partial 的已完成部分，不能声称完整旧/新对照已经结束。初始 180 秒超时保留在 v1。没有报告普遍主机加速比、硬件性能收益或外部校准成功。

## 同源错误的摘要审计

`calibration/haven-summary-audit-v1` 保存了五个真实红测试：两份证据同时篡改 elapsed、accepted、性能门禁或退出/超时状态，旧比较器仍通过。新增独立摘要记账后，24 组完整归档通过，14 个负向检查（含 10 个同源错误）被拒绝。总时长来自轨迹时刻，命令数来自冻结的 4096B 页和 64B 拆分，不从诊断计数反推自身正确性。内部 executed_events 等未完全暴露的事件仍不能宣称已独立重建；这不替代硬件校准。

## 完整旧 CHECK 对照闭合

`calibration/haven-page-check-complete-v1` 已保存原进程完成的全部 24 组：旧 CHECK、顺序比对 CHECK 和索引构建的完整轨迹与诊断逐字节一致，最新生命周期/摘要审计通过，三个大案例最后一次 vector_compute 的 +1ps 破坏被独立拒绝。旧超时及 v2 的 partial 快照保留，未改写为成功。这关闭的是冻结输入的构建间对照，不是物理校准或任意负载下的进展性证明。
