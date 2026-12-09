# 独立证据审稿

2026-11-18。审稿人 review_evidence，非作者。第一轮结论为 **Revise，修改后可批准有边界的证据获取与软件基线实验**。不批准 controller 设计、实际 HBF 吞吐主张或 OSDI/VLDB novelty。

## 审阅范围

已阅读 REPORT.md、DESIGN_DRAFT.md、HARDWARE.md、GRAPH.md、IVF.md，核对 graph_audit.json、ivf_audit_result.json 的结构与关键值，阅读两个 audit 脚本及现有 METHOD/SHARED_GPU_SCOPE。没有运行 GPU、数值实验或改动作者文件。未将正在远程修正运行的 root replay、部分 summary 或尚未完成的物理 certificate 作为结果。

本轮是对已有工件及计算路径的独立审查，不是再次重放原始搜索。graph 审计重新读取真实 CPU-HNSW 访问并核算统计、已有 per-seed 聚合及 bound 算术；不能将其描述为重新执行完整 GPU 搜索或共享设备模拟。IVF 审计则重新执行已冻结设备模型并逐查询核对旧结果。

## 必须修正

### M1：IVF 下界必须显式固定 full-page 输出合同

REPORT 中“固定页、固定bank资源下界 194.1407 us”的标签范围过宽。公式含末页的 `4096/24000` 传输，并固定全部整页输出。因此它约束 cold、all-ready、固定页集合/映射、整页输出的模型完成时间，不能约束同表的 sector arm。sector 时间 193.982 us 低于此界并非矛盾，因为合同不同。

请在 REPORT 表头、IVF 公式适用范围与调度停止语句明确写出 full-page output。只在该合同下使用 0.0723 us 剩余间隙。选择性输出、cache 命中、改页集合、改布局、动态释放均不属于该界。若要扩展下界，应另推并另报，不能直接沿用。

### M2：graph 吞吐松界补足执行单位约束

GRAPH 的 33.554 kQPS 算术与 JSON 相符，但“冻结服务曲线模型”仍不足以防止误用。请明确固定每 query 的 exact-task 数量及经验查询混合、单个串行 GPU 服务通道、允许的 batch 范围和曲线、正任务固定 32 向量槽位的 fixture。其逻辑是必须执行的总任务量乘该动作集合内最小单位服务成本。

该界不约束改变 task 划分、按实际 frontier 数计费、融合跨 step 工作、真实多 stream/persistent 实现或改变搜索路径后的任务量，也不支持以有限窗口完成的简单查询子集推断全混合稳态容量。no-HBF replay 和未来 oracle 保持 witness/归因标注即可，现有文本对此处理正确。

## 已通过的证据边界

- 两条访问来源可信度被恰当限定。IVF 是真实 native 候选加虚拟物理映射，final candidates 全部 t=0 ready。HNSW 是真实 CPU 搜索路径及原生答案一致性记录，GPU 控制与设备时序来自模型。输入哈希证明工件身份，不证明物理布局已落地或动态策略可保持原 DAG。
- 527 queries 与 development64 的暴露历史已说明。循环到达没有被称为独立新查询。当前经验质量点通过没有升级为置信保证。
- 当前最强软件结论足够克制。graph 仅为固定 trace/model 内最强已测普通配置，缺 native GPU graph、record/sector cache 和匹配质量的压缩搜索。IVF 缺物理布局 parity、完整 routing/producer/raw consumer/异步闭环。不能将这些缺口叫作“已有方法解决不了”。
- stage 与整体吞吐区分正确。714 us producer 不能与另一虚拟布局的 194 us 读服务组成实测 E2E。batch service/query 不是可部署 QPS。closed-loop 容量、open-loop response P99 与稳态保证没有被混为一谈。
- 平均 bank/link busy 约 20% 不能排除瞬时热点或依赖路径延迟。100% modeled GPU busy 不能证明实物算力饱和。两者的平均值也不能直接形成互斥的瓶颈百分比。
- sense/drain 两个时序分支、虚拟服务通路与物理 UCIe 的区别、copy publish 后解除 bank 依赖及同预算 HBM staging 已列明。旧数值仍只属于原 overlap 模型，不能被默认升级为严格分支或实际芯片行为。

## root replay 完成后的纳入门槛

终稿复审应检查完整结束标志、预注册分支×种子行数、原始分支文件哈希、冻结参数选择唯一性与源文件冻结。只看逐渐生成的 summary 不足以确认完整性。必须保留修正前失败/无效运行的原因，不能将它们并入有效重复。

新增分支应明确是固定策略敏感性，还是重新调优后的比较。改变 sense/link/GPU/cache/slots 时，未重调结果不能叫该设备上的最佳软件性能。strict 分支检查同 bank prior-read-done 与 transfer 不相交，同时不能将保守分支说成已确认产品规则。GPU 服务缩放仅为条件反事实，不是实测更快 GPU。若测量周期数与旧报告不同，报告变化并只在同一新到达窗口内配对。

完整数值不自动改变当前判决。若采用新数值支持“主要由某资源限制”，至少同时给出 batch 分布、ready 队列/空闲原因、积压及响应延迟，不能只看 completed QPS 或平均利用率。两种子是有限重复，不能支持高精度生产 P99 或分布泛化。

## 设计与下一步建议

批准范围可限于两项独立准备工作。IVF 先完成现有物理重写的独立证书、ID/记录/mask parity 与 native 质量检查。graph 先核验一个可运行原生路径，在现有小数据上检查 trace 对答案、调度和性能的扰动，保留它的合法异步反馈。两条路径不能拼成一个反例。

随后只对一项实际残余实施同前缀配对干预，允许普通基线使用同样信息、预测器、缓存粒度、准入与 dispatch 动作，完整计费 staging 和控制成本。若普通组合覆盖则停止对应机制。若只是缺设备、代码或完整 trace，报告未完成，不以缺证据宣判有/无论文空间。

建议在每个审计工件补存输入/source 哈希和运行结束状态。graph_audit.json 已存 trace hash，但未完整列出映射、profile、per-seed 与 aggregate 的哈希，后续补账能避免审计值与源文件版本错配。这是可复现性建议，不影响本轮已明确限定的读后结论。

**最终批准仍需 M1/M2 关闭，并独立审阅任何新增 replay 结论。当前可以继续证据获取，不能把这种批准写成系统设计或论文贡献通过。**

## 第二轮终稿复核

2026-11-18。已实际阅读更新后的 REPORT.md、DESIGN_FINAL.md、SENSITIVITY.md、IVF.md、GRAPH.md、INVALID_RUNS.md，以及 remote_replay 的 protocol、summary、aggregate、完整日志和两个执行/汇总脚本。没有运行新的数值实验或 GPU 工作。

**判决为 Accept，批准证据审计及小范围原生软件诊断协议。M1、M2 均已关闭。** REPORT/IVF 明确 full-page 下界合同，GRAPH/DESIGN_FINAL 明确任务数量、固定经验查询混合、串行通道、batch/服务曲线和固定 32 槽 fixture 的限制。批准不包含最大稳定吞吐、物理 HBF 瓶颈、controller 必要性或论文 novelty。

### 完整性与数值引用

对下载的结果作了只读完整性检查，九分支×两个预定种子精确对应 18 个条目。18 个逐 run 文件的本地 SHA256 均与 summary 相符，每条 query_count 为 1054，strict 两种不变量在两种子均为零，下载的 replay_attribution.py 与 protocol hash 相符。日志分别以 COMPLETE 18 和 COMPLETE 3 结束。远端汇总脚本逐项核对原始源文件哈希，aggregate 报 source_integrity_pass；本审稿没有再次连接远端重新校验那些未下载的源文件，不能把这一点称为审稿人独立执行了全部远程完整性检查。

核对了各分支聚合值与表格引用，未发现数值冲突。基线、strict、sense÷4、GPU服务÷2、cache32MiB、sense×4 的两个 seed P99 均值分别为约 2.188、2.285、2.052、0.825、1.962、43.908 ms。sense×4 两种子 backlog growth 为 403/389，均按原有限窗口规则报告 overload；其他分支没有被升级为稳态证明。GPU缩放修改的是引擎消费的 `services[*].duration_us_by_batch` 字段，修正前无效尝试已单列，不进入有效重复。

### 允许的解释

- 这些数据支持当前参数、冻结策略和经验混合下的响应敏感性。24k 固定到达率下，正常分支完成 QPS 接近输入率，不能辨认最大容量，更不能以 GPU÷2 完成率略低判定容量退化。
- P99 是两个种子分位数的均值，不能称 pooled P99、置信区间或生产尾延迟。新实验两个 measured cycles 与旧四 cycles 分开，不能拿两次基线的 P99 差异当新机制收益。
- bank busy 属测量窗，exact batch 与 overlap counts 属含 warmup/drain 的全程。SENSITIVITY 已明确这种不同口径。它们可以描述变化，但不能直接配成测量窗内的完整因果分解。
- sense/link/GPU/slots/cache 是改变资源的反事实，strict/credits 改变时序或准入合同。未重调的比较不能称各设备点上的最强策略，cache32MiB 也不是与16MiB同资源的系统胜出。
- 未保存完整 ready 队列和空闲原因，原生 GPU feedback 未重跑。因此数据就绪、batch 与积压的共同变化支持模型内耦合判断，不能唯一分解真实系统的等待原因或证明某新调度可实现同样收益。

### 设计批准边界及一项编辑性清理

DESIGN_FINAL 已将 native feedback、执行等价/同质量轨道、真实预算与最后引用释放、原生能力开启、有限配置格和同前缀干预写成可检查合同。48 配置格及同信息动态选择器是后续计划，不能在执行前称已验证的最强兼容组合。60 s/5 runs、99.9% 成功率和 backlog 规则也是拟执行协议，不是本轮18组已满足的统计保证。

建议按计划先跑一条小规模原生路径，核验已知跨步/跨查询推进与缓存覆盖。IVF physical certificate 和 producer–consumer 闭环独立推进。普通方法覆盖后停止对应机制；缺代码、实物或 fresh test 时保持未完成状态。

DESIGN_FINAL 末句仍写“尚在运行的新增 sensitivity”，与本轮完成状态冲突。应改为链接 SENSITIVITY.md，并说明其已完成且经本轮证据复核。这是状态文字清理，不改变上面的限定批准。
