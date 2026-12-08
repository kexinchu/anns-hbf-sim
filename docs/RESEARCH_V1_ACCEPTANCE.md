# ANNS研究版：入口、阻断项与验收标准

## 本版本的交付边界

唯一受本验收约束的性能入口是 `scripts/research_anns_acceptance.py`：输入原SIFT1M图对应的B2逐步轨迹、冻结C3载荷参数和C2非载荷参数，输出每阶段成本账本、单CTA回归及多CTA共享情景。

这是**显式假设下的驻留ANNS轨迹回放研究版**，不是已经校准的GPU数字孪生。可用于检查计费、因果顺序和相同假设下的资源共享比较。分页EventLab旧闭环、旧max包络脚本保持历史功能，不是这个版本的性能预测入口；不得混用其时间与新账本。HBM/HBF绝对性能与加速比继续禁止。

## 固定阻断项与完成条件

| 项目 | 研究版完成条件 | 实现/证据入口 | 不代表什么 |
|---|---|---|---|
| 统一成本 | 每个阶段唯一ID；总service work守恒；原320条C4总成本一致 | `gpu/anns_costs.py`、`gpu/anns_timeline.py` | 不代表所有硬件活动已建模 |
| 资源时间线 | 到达、CTA准入、阶段依赖和共享完成时间显式；独立oracle通过 | `tests/anns_timeline_contract.py` | 不代表共享规则是实测GPU规则 |
| 多CTA | 同一成本轨迹在明确准入数、SM映射、共享规则下完成回放；所有假设随结果输出 | `processor_sharing` / `ideal_overlap` | 不是保证上下界，不是拟合硬件曲线 |
| 首轮缓存干扰 | prime→noise→一次reload→一次hot；结果oracle、损坏负例和memcheck通过 | `gpu/first_reload.py/.cu` | 不自动证明LRU或cache容量正确 |
| 冻结验收 | 原图、原64查询、5beam；16 fit/48 validation不变；输入和源码hash留存 | `calibration/research-v1/` | C4回归不是新模型实机校准 |
| 未知量 | 物理在途sector容量恒为null；不以软件CTA准入数代替 | 验收JSON及每份timeline输出 | 不会凭曲线填入MSHR容量 |

验收只允许上述范围；不追加故障协议、新索引或新硬件。未来的硬件校准另有门槛，本研究版不会把它们默认为通过。

## 成本所有权：只计一次

- `payload_inclusive`：C4已经计入cache/load服务、issue依赖、shared store/loop和载荷barrier；不得再加一份HBM读时延。
- `compute`：冻结非载荷表中的select、filter、distance等；不含上述payload成本。
- `launch_residual`：冻结的launch/reset/event/unassigned残差。作为每查询外部前缀，不参加SM共享，也不提前占CTA槽。把未归属残差放在前缀是回放约定，不是确认所有残差都发生在launch之前。
- 实测whole-GPU diagnostic仅作比较目标；模拟器墙钟仅记录执行开销。两者不能作为额外stage计费。
- `service_work_ns`是所有作业需求之和，`makespan_ns`和`response_ns`由时间线计算，不能互换。并发区间不能通过逐请求延迟求和得出总时延。

第一轮开发回放曾把launch残差放进SM共享域，审计时已修正。原freeze及结果保留，正式验收使用 `freeze-r2.json` 和 `research-v1-acceptance-r2`，重新完整运行；没有据曲线修改服务参数。

## 多CTA规则与限制

`resident_ctas_per_sm`是用户情景的准入上限，不是物理memory credit数量。固定映射的同SM活跃CTA在processor-sharing情景中均分一个归一化服务资源；ideal-overlap情景中各自保持单CTA服务速率。这两个规则明确可复现，不声称夹住真实硬件结果。

各查询cache历史由原C4的3次warmup独立生成并冻结。**当前不预测不同CTA之间的cache逐出/合并干扰**；结果显式标记 `cache_interference_predicted=false`。没有把C5中任意合成sector容量接进主路径。准确共享L2/issue调度和跨CTA缓存干扰依然是硬件模型的未关闭项。

## 首轮缓存协议

冻结新seed 61001/61027/61043；目标64/512/2048个32B sector；noise为0/512/4096/262144个sector；ca/cg；单warp；7次重复。共72配置、504个kernel。每个目标sector在每个pass只读取一次，区别于C5的256轮循环。

使用clock64并在同次kernel末尾进行clock64/globaltimer转换，转换尾部不在被测区间。prime、noise、reload、hot结果均可观察。固定8192B order数组和统计所需shared开销、指令循环开销包含在此探针中，不能直接把它当原C4原始cache延迟。

## 运行

```sh
python scripts/research_anns_acceptance.py \
  --input resident-b2-warmdiag/results \
  --frozen-c3 resident-c3-acceptance-cycles/frozen-model.json \
  --nonpayload-model resident-c2-warmdiag/frozen-model.json \
  --c4-records resident-c4-acceptance/records.json \
  --protocol calibration/research-v1/acceptance.json \
  --out research-v1-acceptance-r2
```

需要NumPy和原始逐查询轨迹；GPU首轮探针单独需要空闲A6000、CuPy及由同源码编译的cubin。GPU占用守卫拒绝其他计算进程。结果目录必须不存在，防止旧成功结果覆盖失败。

本轮结果见 [RESEARCH_V1_RESULTS_20261203.md](RESEARCH_V1_RESULTS_20261203.md)。
