# 缓存、IVF与基线资产盘点

2026-12-08。只写入本工作流目录；没有移动、删除、覆盖源文件，没有git操作，没有GPU实验或远端访问。manifest每行对应实际常规文件，记录读取时的字节数和SHA256；目录例外、第三方checkout、缓存和符号链接单列在exclusions.json。target是拟迁移路径，不代表已复制。大小≥10MiB默认外置；原始日志、profile、二进制、压缩包与大批量运行结果不直接进Git，保留artifact_target建议。

## 优先保留与语义边界

- **32M/2GiB导航与IVF**：优先保留 FINAL_IVF_RESULT.md、MEASURED_CAPACITY_1792.md、GT_CONTRACT.md、HBF_TRACE_CAUSALITY.md、各冻结协议/分配/身份/独立审计及原生桥接源码。1792MiB缓存条件下ordinary joint是四臂中最快；1536MiB的code-heavy优势不能概括到全部预算。正式服务时间是逐批完整请求服务时间之和，不是连续4096-query wall/QPS，也不是HBF实测。MULTI_CTA append顺序不具备完整在线因果关系；有限bank回放是条件敏感性，不能生成HBF端到端结论。ASSETS_AND_CUVS.md中的早期“尚未测量”需结合后来的正式报告阅读，保留历史而不覆盖。
- **10M/4GiB nav-residency**：完整压缩官方CAGRA导航可驻留是必要强控制。critical-wave训练在独立测试仅少15个含miss波，却增加外读，不能称已实现HBF机制收益。官方与native比较是系统级强控制，native四臂才是同图分配消融。INVALID_query_offset两份旧排名属于明确无效证据，保留错误原因，禁止默认引用。
- **25M T2I**：保留官方连续前缀身份、25M独立GT说明、同源前10M页需求控制和summary/page_trace/verification。旧本地10M字节/行顺序不匹配，不能作为严格扩容计时对照。GPU核心、扣除供数的服务时间、CPU供数完整端点以及独立HBF服务模型分别保留；双槽未实现异步供数重叠。无收益和页覆盖饱和也是有用证据。
- **GEMM / decode / cuVS / native**：冻结实验源码即使重复仍保留出处。FP32、FP16、量化、有效FLOPs与完整端点不可混用；NCU replay和CUDA event stream包络不能替代无profiler端到端。25M及full-IVF有跨GPU工作流依赖，见DEPENDENCIES。
- **ABC与architecture-minimal**：保留六格protocol、源码、config、汇总、质量与预算审核。A6000是GDDR6；host-DRAM/PCIe真实端点、GPU phase envelope、条件HBF模型分别标注。六格模型没有继承EventLab/OCP验收；本轮未重新确认任何历史PASS。
- **早期strict/gate/falsification/oracle**：保留负例、停止判断与边界；固定候选下的oracle/headroom不能升级成在线算法或controller必要性。Gate1未完整通过；被外部GPU打断的原生异步计时无效，失败/准入阻止不计为完成实验。
- **真实native-anns/IVF与GPU RaBitQ**：保留I/O接口、协议、源码与审计，说明真实NVMe的storage-path瓶颈不是NAND/HBF sense测量。GPU RaBitQ反馈旧报告由causal后续修正其解释，不销毁原测量。smalln与rabitq未在派发的GPU排除列表，登记于本工作流，由集成决定最终主题。

## 相邻资产的相关性判断

- HNSW不是按名称排除：hnsw-prefetch/REPORT.md明确研究HBF条件预取，包含ordinary frontier预取覆盖收益的负结果；layout、cheap-prefetch、load、oracle-stop、residual目录保留原代码、精简元数据/汇总和审计链，大trace/索引/逐次运行集合外置。尚未据此认可物理HBF性能。
- BIGANN-1B residency与后续native-anns/IVF具有输入及强基线审查联系；保留未闭合的resident gate和长尾反例，不宣称所有可行压缩索引失败。
- DINO仅保留未完成部署筛查背景；没有合格开放到达四部署前沿。不能纳入正式已执行性能结果。
- bc四目录的实际内容是原生Starling/Octopus B/C比较、host ablation、oracle bounds与controller必要性分析，**不是BrowseComp**。它们直接约束HBF机制主张，保留协议、源码与精简审计。大量展开原始结果与压缩包只登记外部工件，不整包复制进Git。
- 第三方flatnav/hnswlib/upstream等checkout按CONTRIBUTING排除递归哈希/直接提交；这一操作不删除文件，不改变第三方许可证，也不保证所有构建依赖已重新获取。已有patch、版本manifest及LICENSE文件需由集成保留。

## 检查范围与限制

实际执行：文件存在性、流式SHA256、字节数、路径分类、Python AST静态解析。只审阅旧证据，未重跑历史数值审计、索引生成、CUDA/CPU实验或完整测试。依赖路径提取是辅助索引，不是传递依赖闭包；语义选择规则和具体已知无效点均保留在本目录脚本/文档，便于复核。

优先级不等于每个keep-evidence已经人工逐字段验收。manifest是文件级保全/迁移建议；历史性能结论仍以各原协议、质量门槛与审计限定为准。原始数据没有被丢弃。迁移前需处理缺失输入、跨工作流路径、版本pin和数据许可；当前没有发布地址，不声称clone即可重现实验。

## 文件级统计

共 67 个顶层来源、25,136 个文件，9,813,699,826 bytes（9.140 GiB）。扩展来源含BIGANN、DINO与bc四目录；不与原inventory初筛数量直接等同。

| action | 文件数 | bytes |
|---|---:|---:|
| archive-invalid | 6 | 110,303 |
| exclude-generated | 2 | 12,296 |
| external-artifact | 21,964 | 9,756,356,310 |
| keep-code | 1,921 | 10,590,376 |
| keep-evidence | 1,240 | 46,565,265 |
| review-required | 3 | 65,276 |

Python AST检查 1555 个文件，0 个失败；只检查语法，不运行源码。

各来源：

| 来源 | 文件数 | bytes |
|---|---:|---:|
| anns-operation-screen-2026-11-18 | 53 | 7595201 |
| anns-parallelism-gate-2026-11-18 | 23 | 21685257 |
| anns-query-boundaries-2026-11-18 | 21 | 154365894 |
| anns-smalln-pipeline-2026-11-20-evidence.tar.gz | 1 | 31629158 |
| anns-smalln-pipeline-2026-11-20-evidence.tar.gz.sha256 | 1 | 114 |
| anns-smalln-pipeline-2026-11-20 | 1156 | 101811681 |
| bc-controller-gate-2026-11-23 | 3 | 30649 |
| bc-host-ablation-2026-11-23 | 4673 | 318431435 |
| bc-native-closedloop-2026-11-23 | 9887 | 577721407 |
| bc-oracle-bounds-2026-11-23 | 3 | 20678 |
| bigann1b-residency | 311 | 25630129 |
| dino1b-deployment | 3 | 3794 |
| gpu-rabitq-causal-2026-11-19 | 19 | 8534010 |
| gpu-rabitq-feedback-2026-11-19 | 42 | 14724789 |
| gpu-rabitq-online-2026-11-19 | 41 | 14813591 |
| hbf-ab | 8 | 64420 |
| hbf-abc-experiment-design-2026-11-24 | 1969 | 2485666542 |
| hbf-anns-eight-routes-review-2026-11-23 | 11 | 112962 |
| hbf-anns-gate1-2026-11-12 | 65 | 24252433 |
| hbf-anns-strict-2026-11-02 | 10 | 2410924 |
| hbf-architecture-minimal-2026-11-24 | 867 | 140452948 |
| hbf-compute-read-crossover-2026-11-23 | 65 | 5703384 |
| hbf-cuvs-batch-2026-11-20 | 46 | 11492684 |
| hbf-cuvs-full-ivf-2026-11-20 | 51 | 24423627 |
| hbf-decode-gemm-2026-11-23 | 184 | 12760776 |
| hbf-dependency-audit-2026-12-02 | 12 | 247277 |
| hbf-dependency-validation-2026-12-02 | 14 | 93014 |
| hbf-diskann-2026-11-23 | 49 | 8734952 |
| hbf-existing-baselines-2026-11-19 | 18 | 264979 |
| hbf-gemm-25m-2026-11-23 | 13 | 236971 |
| hbf-gemm-async-2026-11-20 | 117 | 26527389 |
| hbf-gemm-issue-2026-11-20 | 123 | 34942564 |
| hbf-gemm-iterator-2026-11-20 | 8 | 8037 |
| hbf-gemm-layout-2026-11-20 | 155 | 24965217 |
| hbf-gemm-sense-2026-11-23 | 13 | 265346 |
| hbf-list-pipeline-2026-11-20 | 42 | 3597929 |
| hbf-native-audit-2026-11-23 | 23 | 6856831 |
| hbf-native-cuvs-2026-11-20 | 26 | 20770251 |
| hbf-native-e2e | 2 | 16992 |
| hbf-nav-budget2g-2026-12-03 | 173 | 2690586 |
| hbf-nav-residency-2026-12-03 | 208 | 1270126 |
| hbf-outofcore-2026-11-20 | 22 | 561429 |
| hbf-page-bottleneck-2026-11-20 | 19 | 29775842 |
| hbf-path-oracle | 11 | 91475 |
| hbf-real-rerank-2026-11-19 | 16 | 3284105 |
| hbf-refine-choice | 6 | 875125 |
| hbf-region-minimal-plan-2026-12-02 | 1 | 14961 |
| hbf-retrieval-profile-2026-11-20 | 30 | 4795622 |
| hbf-sense-retest-2026-11-23 | 15 | 560014 |
| hbf-three-residuals-2026-11-23 | 1093 | 248121653 |
| hbf-threshold-fusion-2026-11-23 | 44 | 5804258 |
| hbf-throughput-audit-2026-11-18 | 56 | 33646365 |
| hbf-v2-round1 | 3 | 20863 |
| hbf-v3-falsification | 8 | 3769629 |
| hbf-v3-native-overlap | 78 | 12366635 |
| hnsw-cheap-prefetch-remote-results | 4 | 442690 |
| hnsw-cheap-prefetch | 337 | 623500624 |
| hnsw-layout-diagnosis | 121 | 209930601 |
| hnsw-layout-generalization | 203 | 3407631448 |
| hnsw-prefetch-load-results | 161 | 18976273 |
| hnsw-prefetch-oracle-stop-results | 75 | 1767322 |
| hnsw-prefetch-residual-results | 1260 | 430496883 |
| hnsw-prefetch | 90 | 213035695 |
| ivf-shared-layout-2026-11-18 | 701 | 23826043 |
| native-anns-io-diagnosis-2026-11-18 | 212 | 400563174 |
| native-anns-timeline-2026-11-18 | 42 | 23639255 |
| shared-layout-oracle | 19 | 374894 |

## 最终一致性结果

`integrity-check.json`：PASS。25,136行源/目标唯一，源文件均存在且大小一致；全部SHA256由实际读取文件计算；≥10MiB以及所检查日志/二进制/profile/归档扩展均外置。最终manifest SHA256：`caebc7906f812b9eeac37b128280ff4c999dbcb370206761b965e07bfeb30292`。独立重复全量哈希未执行；提供verify_manifest.py供集成复制后逐一验证。再生成需要先运行curate.py、再运行finalize.py以应用明确无效点和大批量输出外置规则。

文件级盘点交付无阻塞。完整复现实验仍受DEPENDENCIES.md中的缺失本地输入/内核、远端持久工件核实、跨主题路径和冻结环境恢复约束。
