# 小图正确性结果（2026-12-02）

**状态：本轮小图功能合同通过；不开放大规模或性能实验。**

最终证据为 `evidence/run-002/`，不是早期开发运行 `run-001`。最终生产代码运行 33 个 case（11 种配置 × A/B/C），A/B 每轮决策与独立参考一致，r=0 时 A/B/C 决策一致；完整遍历的 A/B/C 均为 Recall@3=1。C 的候选池确有变化，单槽/紧内存下也正确退化为没有额外激活。

- CTest：`hbm_contract`、`resource_contract`、`page_candidate_small` 共 3/3 通过，记录在 `evidence/ctest-final.txt`。没有宣称整个仓库 99 项测试全部运行。
- 最终独立重放：33/33 正常 trace 通过，15/15 故意破坏的 trace 被拒绝，见 `evidence/run-002/reaudit.json`。其中包括单独追加的 C 评分前激活反例。
- 实际生产状态机的零读取预算、零评分预算均显式失败，见 `evidence/hard-budget-rejections.json` 及相应失败 trace。没有把预算耗尽作为正常搜索结果。
- 默认 C 在 query_done 后仍有请求，最终排空并完整计费。完整 I/O、评分、激活、逐轮 frontier、预算与地址证据均已保留。

| 默认查询 | 决策次数（含终止） | 页读取 | 评分向量次数 | Recall@3 | 逻辑峰值 bytes |
|---|---:|---:|---:|---:|---:|
| A | 6 | 9 | 18 | 2/3 | 24320 |
| B | 6 | 12 | 24 | 2/3 | 32768 |
| C | 6 | 12 | 24 | 2/3 | 32768 |

默认 C 额外激活 1 页，候选池发生变化，但展开节点序列与 A 相同，**没有减少决策次数，却增加了读算**。这是功能夹具上的反例，不能据此推广为方法有效或无效。合成服务时间和 32 节点数据不用于性能结论。

## 保留的失败与修复

1. `smoke-A.stderr`：逐个写入初始化超出驻留碎片预算。
2. `smoke2-A.stderr`：分段初始化后继续使用旧时间戳，违反输入边界。
3. `smoke3-A.stderr`：合并初始化写入仍超过配置预算。修复为足以容纳最多 64 页初始化的显式 4096 fragments 上限；搜索自身仍有独立有限 frame 上限。
4. `smoke4-A`、`smoke5-A`：错误地把在途工作阶段的 `workload_success=false` 视为失败。修复为逐个 completion 验证逻辑成功、advance 验证合法状态、最终 drain 再验证 workload 完成成功。
5. 所有 `.counterexample.json` 是有意变异的失败证据，不是待修复的正常案例。

早期 run-001 执行期间继续完善了预算与审计，因此其结束时 source hashes 不能视作该次运行开始时的完整源码快照。它仅作为开发历史保留。run-002 的 runner/bridge 是最终执行版本；随后收紧了 oracle 的固定内存预留检查，并通过 `verify_saved.py` 对全部 run-002 记录重新验证，`reaudit.json` 保存最终 oracle hash。`final-source-manifest.json` 是最终交付源码摘要。

## 仍不能推出的结论

本轮没有硬件带宽校准、GPU 评分/选择成本、HBM 时序与真实分配、跨查询批处理、公平质量下的吞吐比较；也没有复现 CAGRA/Starling/MARGO 的完整实现。图与页目录固定，只有一个 32 节点夹具、两个查询，覆盖语义边界而非数据分布。若继续，首先应分析何种候选激活真正改变有效展开及依赖链，不能直接把这次通过当作 65K/1M 或 HBF 性能实验的放行。

离线复核（不运行模拟器）：

```sh
python3 page-candidate-small/verify_saved.py page-candidate-small/evidence/run-002
```
