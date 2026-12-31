# 一次读干扰刷新会让读请求多等多久

2026-12-22 UTC。E033 资料补查，F318–319。仅复核公开原文并换算既有数据，未新跑测试，未对实物 HBF 做时序标定。两路独立资料检索分别覆盖 HBF 与商用 SSD，协调者复查原文和算式。

## F318 · 前台读延迟的直接证据

|来源|观测或要求|可以推断什么|
|---|---|---|
|[Vigil-KV，USENIX ATC 2022，§2.2 图 2c 及正文](https://www.usenix.org/system/files/atc22-kwon.pdf#page=5)|1.92 TB NVMe 平台，对热点块预处理后随机读。read reclaim 期间，前台读最高 2.5 ms，约为典型的 32 倍|典型值约 78 µs，峰值比典型读多约 2.42 ms。文中 9.8 ms 属于垃圾回收|
|[PAHT，§3.2 图 5](https://www.mdpi.com/2673-4117/7/10/563)|两款商用 176 层 TLC / QLC SSD，4 KiB 随机读、QD32、6 小时。作者将超过 4 ms 的延迟波动归因于读刷新|另约 1 ms 的尖峰归因于读重试。论文未在该实验中明确 SSD 接口|
|[KIOXIA，ISSCC 2020，论文 13.5，会议技术摘要](https://www.isscc.org/s/2020-Press-Kit.pdf#page=53)|1 bit/cell 3D NAND，编程 75 µs、读 4 µs，支持编程与擦除挂起，报告随机读低于 50 µs|芯片级时序，说明可挂起影响前台读等待。没有给出 HBF 或 NVMe 读刷新的单次平均增量|

SSD 数字指受影响的读延迟尖峰，不能反推每次刷新平均惩罚或直接校准 HBF 同 die 排他时长。一次刷新可能影响零个、一个或很多个前台请求。

[OCP HBF v0.7.0 §5.7](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=63) 给出从第 0 页重发整块的方法。[§11.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118) 要求避免同 die 同时发读与刷新命令。按 [§11.5.1.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=120)，读计数超过门槛但仍可纠错时，主机可按负载选择刷新时机，建议尽快处理。触发读可以不等待整块重写。未找到公开的 HBF 实物单次前台延迟分布，规范也没有给出固定的连续停读时长。

## F319 · 换算到 E033 的 256 页块

全串行假设下，写擦工作量为页数乘以单页编程时间再加一次擦除。需逐页读回旧向量时，按项目 20 µs 的感测时间另加 5.12 ms。仅计介质操作，省略控制器、链路、纠错等费用，也不引入额外并行。若写入预擦除新块，源块擦除可另行排程。

|参数来源|单页写 / 整块擦|256 页写擦|再加 256 次旧页感测|
|---|---:|---:|---:|
|[FLINT，p.6](https://arxiv.org/pdf/2608.25062#page=6)|50 µs / 3 ms|15.80 ms|20.92 ms|
|[A Discrete-Event Simulation Framework for High-Bandwidth Flash，表 III 与 §IV.B](https://arxiv.org/pdf/2612.04793#page=4)|100 µs / 1 ms|26.60 ms|31.72 ms|

FLINT 原文的 54.2 ms 对应 1,024 页，未计读出，在该文原地刷新对照中挡住目标 plane 的前台读。第二篇的写擦参数也明确标为假设。这两个换算点代表两套工作量，不能解释为实测上下界。

## 对 SPANN 时钟的意义

连续不可中断窗口长度记为 B。忽略排队和其他冲突，恰好撞上该窗口的读需要等剩余时长。如果到达点在窗口内均匀分布，条件均值为 B/2。对没有撞上的读，这一项为零。整段 SPANN 等待还受发页先后、可重叠工作和多个域共同影响。

由[前一轮闭环数据](closed.csv)可复算每次触发分摊的总运行时间增长，计算方法为 delta_cycle_us / trigger_per_batch。1 ms 连续阻塞假设下为 414.667 / (237/256) = 447.91 µs/次。对应查询均值增加 0.8085 ms，P99 增加 1.6208 ms。分摊值衡量吞吐损失，不代表单个读或某个查询必然等待的时长。

下一步需独立建模每块的总维护工作、同域不可中断时长和受影响资源范围。保持读、写、擦总量守恒，分别对照整块阻塞、页间允许前台读、可挂起写擦。若采用挂起，另计保存与恢复费用。原 250 µs 指在给定触发频率下仍能达到 34k QPS 的已测阻塞点，不能推断将长刷新切成多个 250 µs 时间片后仍能达标。
