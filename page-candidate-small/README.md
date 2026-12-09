# 页候选扩展：32 节点独立参考与 EventLab 连接

本目录是唯一的实验根目录。只运行小图功能检查；未启动 65K、1M、GPU 测试或性能比较。`evidence/run-NNN` 是不覆盖历史证据的测试运行记录，不是另建实验项目。

## 实现合同

| 版本 | demand 页 | 关联页 | 评分后的激活 |
|---|---|---|---|
| A | 当前 frontier 所选节点的未见邻居所在页 | 无 | demand 页内全部节点参加下一次决策 |
| B | 与 A 相同 | 每个 demand 页的前 r 个目录项，有限并发 | 推测分数留在 cache；只有后来成为 demand 才激活 |
| C | 相同的生成规则，激活后路径可改变 | 与 B 相同规则、相同资源上限 | demand 就绪的决策点，将 cache 内已评分关联页也激活 |

A 是本实验的页扩展强对照，不是原版 CAGRA，也不声称复现 Starling。B/C 是规则明确的探索实现，不代表已经发现新算法。目录只由静态出边跨页计数生成；相同计数按 page ID 排序。查询距离只在实际完成读请求并评分后使用。没有用 GT 或未来轨迹选择页面。

候选状态区分 `score → activate → decision → expanded`。每个 epoch 的 demand 页全部激活后才更新有界候选池；已截断节点不重新加入；按 `(精确平方 L2, node ID)` 排序。停止条件是池内没有未展开节点，返回 top-3。C 的额外激活可改变有界池内容，**不保证召回单调提高**。需求优先发射；已发射的预取不可抢占，可能阻塞后续需求，因此没有“预取不影响关键路径”的保证。

## 数据与独立检查

固定 32 节点、4D 整数值 FP32、16 个 4096 B 逻辑页，每页两个 32 B 记录（ID、degree、完整向量、两个邻居槽）和 padding。包含精确距离平局、重复邻居、空邻接。小页利用率是有意的功能夹具，不用于推断实际页布局或带宽。查询、入口、图、目录均保存在各次 `fixture.json`。

- `fixture.py`：生成 backing bytes；`runner.py`：在线状态机；`eventlab_bridge.cpp`：真实 EventLab `SimulationSession`。
- `oracle.py` 不导入 runner、解码或生产距离函数。独立标量遍历验证 A/B 每轮候选池、展开节点和终止；另按事件重放验证 C 的候选激活、需求来源、距离、完整邻接与最终结果。
- bridge 使用真实写生命周期初始化 token，然后真实 read completion 才开放 Python sidecar 对应物理地址的字节。EventLab 验证内容 token；它不携带完整向量 payload。sidecar 的页哈希、反向映射、ID、边、距离另行检查，不能声称模拟器原生传输了 FP32 内容。
- 每次读保留准入、物理地址、not-before、完成时间；独立审计与 bridge 原始交互逐项比对。生产者在当前时刻之后 1 tick 提交，避免重入已关闭时间戳。
- 全遍历 beam=32 的结果必须等于独立暴力 top-3；普通 beam=8 只报告 recall，不强制 C 等于 A。

## 资源与证据边界

每个 pending read 或尚未完成评分的页占一个 frame；frame 在评分结束后转为有限 cache。激活后的距离、邻接和标志放入预留固定状态。明确计费：

`fixed = 32×64 + 16×32 + beam×16 + slots×64 + 256 bytes`

`used = fixed + (pending + score_tasks + cached_pages) × (4096+128) bytes`

这是紧凑逻辑表示的容量合同，包含有界目录/队列、候选池、状态与页分数余量，**不是 Python RSS 或真实 GPU HBM allocator 实测**。默认 4 frames、3 cache pages；单槽、双槽、单 cache 和仅容纳一页的总容量分别施压。读请求上限 128 页，评分上限 256 个向量，耗尽则显式失败，不当作正常 ANN 停止。评分是单服务者的合成固定时间预约；没有接入 HBM 时序或 GPU kernel，不能以这些时间报告硬件 QPS。

查询返回后必须继续 drain 所有推测读取和评分；其字节、工作和驻留仍计费。每次 case 有 120 秒 watchdog，CTest 有总超时。正常测试覆盖 A/B/C、正反物理映射/需求发射序、慢评分、慢介质、r=0、宽展开、全遍历、平局。反例包含提前评分、B 泄漏、错地址/内容/距离/边、重复完成、漏算字节、内存/读取/评分预算、错误终止和缺少 drain。

原有性能门禁保持关闭：`hardware_calibrated=false`, `performance_ready=false`。本实验不能证明 HBF 关键链存在，更不能证明 C 减少真实 GPU/HBF 时间；它只提供后续机制实验所需的可审计语义底座。

## 复现

在仓库根目录，使用可用的 CMake/CTest（本机工具位于 `/private/tmp/hbf-dependency-audit-env-20261202/bin/`）：

```sh
cmake -S . -B page-candidate-small/build -DCMAKE_BUILD_TYPE=Debug -DANNS_FCFS_INDEX=CHECK -DANNS_DEVICE_INDEX=CHECK
cmake --build page-candidate-small/build --target page_candidate_bridge resource_contract hbm_contract -j4
ctest --test-dir page-candidate-small/build -R '^(resource_contract|hbm_contract|page_candidate_small)$' --output-on-failure
```

每次 suite 新增一个编号 evidence run，保留完整 trace、bridge JSONL、有效配置、stderr、输入和摘要，失败也不覆盖。初始 `smoke-*` 保留接入时发现的问题：初始化碎片预算不足、提交边界错误，以及错误地在尚有在途请求时要求 `workload_success=true`。当前适配器在每个 completion 检查成功、advance 检查合法状态，最后 drain 时检查整个 workload 成功。
