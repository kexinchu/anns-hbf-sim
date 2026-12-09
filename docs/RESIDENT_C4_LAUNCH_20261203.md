# C4：kernel 边界与 resident warp 约束修正（2026-12-03）

## 结论边界

C4 是单 CTA、1–8 resident warp、每 warp 一个依赖载荷指令的诊断模型。保留 C3，独立版本化 `gpu/payload_model_v4.py`。没有改变 C3 的任何服务时延、issue cadence、cache 容量或非载荷拟合系数。这里的通过只针对下述机制与冻结数据；不是 HBM/HBF、完整 GPU 或 OCP 性能验收。

## 修正及依据

1. 显式 `begin_kernel/end_kernel`：依赖 kernel 之间清除 global L1，保留 L2；同一 kernel 的后续 stage 保留 L1。NVIDIA [PTX 12.1.1 cache operators](https://docs.nvidia.com/cuda/archive/12.1.1/parallel-thread-execution/index.html) 要求驱动在依赖 grid 之间失效 global L1，并规定 `.cg` 绕过 L1。该边界不能推广为所有并发 kernel 的行为。
2. B2 的四个活跃 warp 不是设备固定的四请求限制。C4 用实际 resident warp 数约束各 warp 的依赖指令；测试覆盖 1–8 warp，超过范围拒绝。这里没有测得物理 MSHR 上限，也不模拟一 warp 内多个独立请求、多个 CTA 或其他 kernel 争用。
3. `Engine.stage` 本来就是同步 stage，返回前完成所有在途请求。新增 launch 生命周期没有用清空未完成请求掩盖竞争；不支持异步重叠 stage。

## 独立实验与测试

在 cloudsys02 空闲 GPU1（RTX A6000，UUID GPU-474505f8-4b3d-0ba7-65de-8014425baee0）运行两次读取探针：三次前序 warmup kernel 后，在同一 kernel 内记录第一次和第二次读取。1/4/8 warp、5 个工作集大小、default/ca/cg 三种策略，共45配置×5重复×2校验=450次校验通过。输入来自原训练查询的地址，未用于重新拟合。

4 warp、16向量：default 第一次/第二次为3612/1573 ns；ca 为3288/1343 ns；cg 为3404/3393 ns。小工作集的同 kernel 重用收益在绕过 L1 后消失，支持缓存边界修正。128向量（64KiB）重用收益很小。不同 policy 的指令开销不同，不能把这些绝对时间直接作为原内核服务系数。SM、原始 cycle/globaltimer 与 checksum 均保留。没有硬件 hit-rate/MSHR counter（权限不足），不能把模型命中统计当实测。

负例将输入每元素加1，首个校验即失败，退出1；memcheck 完整450次校验，退出0、0 errors。

CPU 新增100组独立逐 tick 调度差分、跨 kernel L1/L2 与 cg 的人工 oracle、超过4个并发请求的 witness、7项非法生命周期/策略/并发数负例。原有150调度差分、200独立缓存转换、11负例及统一计时 mutation 测试继续通过。

## 冻结与评估

- 直接读取 C3 frozen-model，保留 SHA256 和完全相同 config；不重新拟合。
- 非载荷只使用原16条 fit 查询；同图64条查询中后48条评估，5个beam共240条验证记录。
- 微基准使用原来冻结的 validation n/并发配置。它们已用于发现缺陷，因此属于修复后的回归验证，不是全新的盲测集；新 cache-policy 干预提供额外因果证据，仍不能代替更广泛独立工作负载。
- 各组继续使用 median≤10%、P95≤20% 的口径，不放宽门槛。数值结果见 evidence 的 micro-validation、records、verdict 与 summary。
- 所有 GPU 时间对应同查询 warm diagnostic，不与 CPU 端到端或模拟器墙钟混比。

## 仍未关闭

L1/L2 容量与全相联 LRU、完成时填充、有效服务时延仍为简化模型；visited/query 等缓存干扰未模拟；多 CTA/SM、物理在途事务容量、跨 SM L2 争用及更大工作集尚未验收。A6000 是 GDDR6，不能校准 HBM/HBF 介质。原先的 OCP/HBF 协议与外部曲线差距不因本次修复自动关闭。整体 `overall_accepted` 保持 false，不给出 HBM/HBF 性能结论。

## 最终结果

12个微基准组全部满足原数值阈值。预热分散访问 median/P95（%）：1 warp 1.31/5.53；2 warp 0.20/8.30；4 warp 0.66/10.09；8 warp 2.25/5.40。8-warp 冷访问为2.62/5.68（C3原为80.75/83.05）。

同图同查询48条×5 beam的总 GPU diagnostic 误差如下；数值与C3完全相同，说明修正没有破坏原B2单kernel、4-warp路径，但也说明只看ANNS聚合误差会漏掉机制错误。

| Beam | median误差 | P95误差 |
|---|---:|---:|
| 16 | 4.03% | 5.42% |
| 32 | 2.08% | 3.29% |
| 64 | 2.51% | 3.29% |
| 128 | 1.88% | 2.26% |
| 256 | 1.21% | 3.04% |

相关8项CTest最终全部通过。首轮旧HAVEN oracle因远端缺fixture失败，补齐本地原fixture后通过；未修改oracle或阈值。完整重放墙钟202.13秒仅代表模拟器运行开销。

证据目录：`gpu/evidence/resident-c4-20261203/`，含原始boundary samples、失败负例、memcheck、CTest、冻结模型与逐查询结果。
