# Layout 工作流交付摘要

2026-12-08。完成文件级盘点；未删除、移动、修改原文件，未 git add/commit/push，未运行新 GPU/CPU 数值实验，未连接远端。写入仅限本 layout 工作目录。已读总 PLAN.md、inventory.json、git-status-before.txt 和后续 CONTRIBUTING.md 约束，既有修改未覆盖。

## 范围与数量

实际清单共 **1,490 文件，2,418,813,060 bytes（约2.253 GiB）**：trace-page-layout-10m-2026-12-03 非 single-query 系列 1,436 文件 / 2,417,620,928 bytes；hbf-blockgraph-2026-11-24 53 文件 / 1,184,050 bytes；hbf-blockgraph-plan-2026-11-24 1 文件 / 8,082 bytes。

manifest.jsonl 每行均为实际存在的普通文件，target=experiments/layout/<原相对路径>。所有行有实际 bytes/SHA256；外部工件附 artifact_target=artifacts/layout/<原相对路径>。这些是建议目标，尚未复制。20 个排除条目在 exclusions.json，包含缓存目录与交由 GPU 工作流的 single-query 文件/目录；没有把目录冒充文件条目。

| action | 文件数 | bytes |
|---|---:|---:|
| archive-invalid | 20 | 568,354 |
| external-artifact | 544 | 2,283,718,373 |
| keep-code | 144 | 487,846 |
| keep-evidence | 781 | 134,035,780 |
| review-required | 1 | 2,707 |

可直接评审的 keep-code/keep-evidence 为925文件、134,523,626 bytes；另20份失败证据需要历史归档，1份冲突源码需审查。小型逐查询 NPZ 保留配对统计与质量审计价值；原始trace、训练数组、布局、压缩包、profile、可执行二进制和机器日志不进入普通Git。external-artifact不是丢弃；本轮无复制，磁盘占用仅新增盘点文本。

## 优先保留及语义边界

- 根 PROTOCOL/REPORT/RESULT_TABLES、结果元数据、闭环引擎与独立检查源码：初轮验证选参在测试召回低于95%的三个输出单独archive-invalid；后续新测试与95%曲线插值分开。实际配置点和回顾性插值不能混写。
- static-rule-v1 的 R0-16 无稳健同召回优势，属于有价值的负结果；trace-analysis的全量漏斗与正/负/无变化案例保留，事后选案例不能当独立总体证明。
- layout_swap 的短窗口只是诊断特征，完整反事实及答案/资源门槛才是标签；budget_optimizer、cap_ablation、recall_gate 的新增泛化收益未建立，不能把原共现布局收益归给后续优化。
- latency-v1/v2 全部属于本范围。保留冻结源码、配置、ERRATA、CHECKS与摘要。fixed8突发、4096查询质量曲线、95.5%插值、GPU阶段实测与未校准HBF模型的边界必须持续标注；不能声称原生GPU完整搜索或HBF硬件验收。
- preliminary.tgz 为修正前快照，initial_two_worker_incomplete/timing_initial_fixture_failed 不作为默认结果；外部工件也保存失败状态。NVRTC初次失败不否定后续nvcc校准。block_ncu_all.csv是权限错误，无计数器结果。
- blockgraph负结果保留：当前高召回原型读页约为所测压缩CAGRA的17.89倍；CPU控制器wall、CUDA就绪阶段和HBF模型时间分开。不能推广为所有块图失败。计划文件保留为当时假说，不改写成已完成全部计划。
- A6000实际为GDDR6显存；所有HBF服务数值是模型。冻结重复源码保留实验出处；不扁平合并，也不发布第三方checkout。

## 本次实际检查与阻塞

116个Python文件只做AST语法解析，通过；没有导入执行实验代码。历史哈希抽核覆盖blockgraph sha256.json及latency-v2 runs/manifest.json：42匹配、1不符、4本地缺失。该抽核不是对所有历史哈希的全覆盖。四个tar包只列成员，不解包，不把内部文件重复算入manifest。checks.json提供详细记录；verification.json为全1490文件第二遍覆盖/哈希复核结果。

关键阻塞：blockgraph gpu.cu与历史哈希不符（目前等于gpu_tensor.cu）；其queries/GT/order/inverse等本地缺失；布局基础数据和训练布局依赖远端；latency历史模拟器无Git身份，本地现有静态库与测量库不同。依赖和准确路径见DEPENDENCIES.md。这些阻塞完整复现声明，不阻塞盘点交付。没有声称复验旧PASS、GPU校准或硬件性能。

总集成还需处理路径映射、外部资产介质和授权、当前.gitignore隐藏results/log、跨baselines的model.py依赖、历史源码追回与第三方许可归属。其他工作流单独处理single-query系列，本清单无重复归属。

## 交付与复查

主交付：manifest.jsonl、DEPENDENCIES.md、SUMMARY.md。附exclusions.json、checks.json、verification.json、curate.py与verify.py。curate.py用于生成本工作目录清单，verify.py只读原文件，不调用旧验收脚本。

```sh
python anns-hbf-sim/docs/curation/2026-12-08/workstreams/layout/verify.py
```
