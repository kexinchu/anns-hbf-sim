# 独立新颖性审稿

2026-11-18。审稿人 review_novelty。首轮结论为 **Reject 论文主张，Conditional accept 原生基线诊断计划**。本轮阅读 REPORT、DESIGN_DRAFT、HARDWARE、GRAPH、IVF，并重新打开一手论文的设计章节。未运行数值实验，未重新验证原始测量或源码实现。

## 1. 先例覆盖

|先例|核查到的机制|对本设计的约束|
|---|---|---|
|[FlashANNS §4.1–4.3](https://arxiv.org/html/2507.10070)|使用较旧候选堆提前发起下一步 I/O，query-grained 并发，按计算/I/O 成本选择 graph degree|异步、跨查询进展、更多计算换隐藏等待均已有直接先例。该路径可改变搜索过程，不能当作冻结 CPU-HNSW trace 的等价重排|
|[FlowANN §3、§6.2](https://www.usenix.org/system/files/osdi26-zhao.pdf)|discovery–expansion 窗口支持延后部分发现。自适应同步限制过度延后。§6.2.2 明确将已在 GPU、仍可延后的节点留至下一步，使工作量匹配 thread teams|“就绪时序改变有效 GPU 工作粒度”已经被直接研究。不能仅将该现象换称 readiness–batching coupling。图边的可延后性也不自动授权延后任意 raw-vector 精排|
|[Jasper §4.1–4.2、§5、§6.5–6.6](https://arxiv.org/html/2601.07048v1)|block-per-query、控制状态与加载优化、RaBitQ，以及资源占用和 roofline 分析|当前 primitive 服务曲线不能代表原生 GPU 搜索极限。Jasper 的 §4.4 是构建/更新 batch，引用查询吞吐时不应混用|
|[VeloANN §3.2–3.4、§4](https://arxiv.org/html/2602.22805v1)|record buffer、压缩布局、记录共置、top-B 异步预取与 cached candidate 优先|record/sector cache、locality packing、利用已缓存候选推进都应进入相容基线。cache-aware beam 改变搜索顺序，需要重新对齐质量|
|[RUMMY §4.1–4.4](https://www.usenix.org/system/files/nsdi24-zhang-zili-pipelining.pdf)|跨查询传输复用、cluster balancing、重排分组和 GPU cache 管理|计算/传输/缓存联合优化并非新抽象。IVF 与 graph 的算法差异不意味着这些调度原语可被忽略|
|[RaBitQ-SSD §4.3](https://arxiv.org/html/2610.02652)|有限在途、页级合并与排序、提交前按更新阈值重检|不可逆提交前保留决策权已有先例。其概率质量合同必须与确定性等价合同分开|

这些作品没有逐一证明当前 HBF 实例已被解决。因此可以继续测试未覆盖的实例，但不能由“没有同名 HBF 方法”推出新颖性。也不应把以上系统不加语义检查地拼成一个虚构基线。先运行一条原生路径，再加入与其兼容的已知能力。

## 2. 对唯一保留问题的判断

这个问题具有有限的诊断价值。共享模型中提高供给提前量会改变 GPU batch，足以反驳“GPU busy=100% 所以 I/O 不再重要”的解释。它尚不能证明原生系统存在同类损失，也不能证明 HBF 特有。

当前缺少的不是一个新的联合优化器名字，而是以下闭合证据：在真实原生搜索的同一前缀，已到达且合法可消费的需求足够明确；基线因为具体的提交、暂存或 dispatch 决策付出损失；一个仅用相同在线信息的合法行动能够减少损失；FlowANN 式跨步平衡、普通有限合批、多流/持久执行与同信息成本规则不能以相近代价复制收益。最后一项仍未找到技术阻碍。

因此建议把唯一问题固定写为“**原生强基线下，已知数据需求的服务与 GPU dispatch 是否仍有可观测、可低成本消除的残余**”。“释放顺序”可能指请求暴露、结果发布或内存释放，不宜在 REPORT 中单独承担主旨。它应与 DESIGN_DRAFT 的供给/dispatch 合同一致。

最有区分力的干预是同一真实前缀下的两种合法次序。明确改变的是已知页的 issue 顺序、返回后的发布顺序还是 GPU ready 工作顺序，只选其中一个。后续重新执行原生反馈。若只有预测未来节点或改动原生路径才有效，应切换到相应预测/质量合同，不能保留原来的等价调度解释。

## 3. 现在应停止什么

1. 停止当前固定-ready、固定布局 IVF 的新调度主张。报告的模型调度已经接近对应资源下界，普通 query 池化又覆盖部分 bank 尾部。此判断不限制改变页集合、布局或原生算法。
2. 停止当前 PQ 预取主张及只优化该 PQ scorer 的救援路线。即时免费且重调的该提案仍无净收益，未来 oracle 没有提供可部署信息。不要将结论写成所有更快 GPU kernel 都无价值，原生搜索可以改变任务数和依赖。
3. 停止将扩大 bank buffer、普通 page/record cache、FR-FCFS、生命周期 refcount 或有界 staging 单独当成贡献。它们是必须实现正确的机制。
4. 不启动 controller 改造。硬件规范、实际 buffer 组织和接口可见性已在本轮被正确区分，尚无需要新增 pin/tag/cancel 能力的实例。
5. 不把审计或适用边界自动改称论文主旨。若要做测量/模型论文，仍需独立预测、跨负载验证、硬件校准及与已有解释不同的可验证判断。

## 4. 诊断计划通过前需修改的四项

- **M1，统一问题。** REPORT 的“已知需求释放顺序”与 DESIGN_DRAFT 的“供给与小任务耦合”统一到上述具体合同。明确这是一项未证实问题，观察本身已有 FlowANN/RUMMY 先例。
- **M2，标出最直接的杀手基线。** 在原生 graph 路径中显式包含或解释未复现 FlowANN cross-step balancing、native feedback 与等待时跨 query 进展。不能仅打开异步 I/O 后宣称完成 FlowANN 能力比较。对替代实现说明其等价能力范围。
- **M3，限制工程投入。** 一条原生 graph 路径先完成低扰动 trace、已知能力开关对照与普通合批扫描。只有出现具体前缀才扩展新策略或超显存实验。IVF physical parity 可独立推进，但其完成与否不是 graph 新颖性的前置条件，也不能把两者收益拼接。所有重大缺失基线应标注 gap，不能无限追逐“穷尽全部工作”。
- **M4，缩窄负结论。** GRAPH/DESIGN 中对“更快评分 kernel”的否定限定在当前 PQ 预测器和冻结模型。先知 witness、no-HBF replay 与固定服务曲线下界均不裁决原生算法。超过 10% 只通过项目影响门槛，不通过 novelty。

上述改动完成后，我支持执行这个有边界的软件诊断。其成功交付可以是“普通机制足够，停止”，无需产生新系统。当前没有发现能支撑 OSDI/VLDB 核心贡献的具体未覆盖残余。

## 5. 审核状态

首轮：诊断计划 Conditional accept，M1–M4 待作者终稿核对。论文新颖性 Reject。controller 必要性未成立。原始性能数据有效性由独立实验/硬件审稿负责，本审核不替代它们。

## 6. 第二轮终稿核对

2026-11-18。重新阅读 DESIGN_FINAL.md、更新的 REPORT/GRAPH，以及 SENSITIVITY.md。**M1–M4 均关闭，批准有边界的软件诊断协议。论文 novelty 继续 Reject，controller 必要性仍未成立。**

|意见|关闭依据|
|---|---|
|M1|DESIGN_FINAL §1 与 REPORT 当前决策均限定为强原生能力之后的服务/dispatch 残余，并明确 FlowANN/RUMMY 已覆盖就绪时序与 GPU 粒度的观察|
|M2|DESIGN_FINAL §3 将原生 feedback、cross-step balancing、自适应同步与等待时跨 query 进展列为最早对照；仅开 async I/O 明确不算复现|
|M3|§3、§6–7 限定一条原生 graph 路径和有限配置格，先找具体前缀再扩展；IVF correctness/parity 独立推进，禁止拼接收益|
|M4|DESIGN_FINAL §2 与 GRAPH §7.4 将负结论限于当前 PQ proposal/scorer 和冻结模型，保留原生 kernel、任务划分及搜索路径的空间|

有限 48 格是可执行的筛选预算，不是穷尽所有方法的证明。“最强已测试配置”表述正确。若某个新候选依赖该格以外的动态动作或信息，必须同步扩展相容基线后重审，不能凭这 48 格宣布已有方法无法解决。当前无候选时不建设通用优化器，能够避免无证据的工程扩张。

新增 18 组敏感性没有改变新颖性判决。它们表明冻结模型中响应和 batch 会随供给/服务参数变化，也显示 batch 更大不是普遍目标。固定到达率、资源移除或扩容、固定策略和模型时钟均不能构成一个同预算新机制的正例。两 seed 的 p99 均值也不提供论文收益置信证据。本文只审核其推论范围，不替代结果完整性审计。

最终批准对象是“运行普通原生能力，寻找或排除一个具体残余”的研究步骤。尚无具体新机制、可部署收益或 OSDI/VLDB 主线通过审核。若普通能力覆盖损失，按协议结束该方向即可。
