# OCP 正常读取运行过程审查

后续进展见 [E036](../experiments/E036_detailed-hbf-p0/README.md) 与[现行验收边界](ACCEPTANCE.md)。下文关于拒绝 burst 的论述针对审查时版本。新入口只在产品能力与执行配置都允许时启用页内读 burst。旧配置仍默认关闭。

审查代码：adfda06。规范：OCP HBF High-Level Base Die Specification v0.7.0，2026-08-03。
本轮是源码与已有证据核对，没有运行新测试、没有新增机制。历史测试仅证明所列范围；当前 CI 状态另行查看。

用户确认没有 HAVEN 源码/元数据。本轮优先级改为 OCP 机制符合性；HAVEN 曲线复现不再是确认协议行为的先决条件。`NORMAL_READ_FREEZE_ZH.md` 保留为近存研究目标，不能把它的 HBM2E 路径当成 OCP UCIe 产品路径。

## 结论

核心正常读取骨架已实现，但不能宣称必需特性已经全部实现且在 ANNS 主路径验收通过。应区分：已有独立参考证据、仅声明模型策略、未覆盖实际接口、可选功能不启用。

| 审查项 | 当前实现和证据入口 | 判断 |
|---|---|---|
| 64B 命令和 4KiB 页面区分 | `src/ocp_profile_contract.cpp`；`ReadPath::submit`；HostDriver 分片 | 有配置和协议差分证据；不是 AXI 逐拍验证 |
| 同 ID 顺序、不同 ID 可乱序 | `ReadOrderTracker`、`DeviceDriver::admit`；`tests/protocol_diff.py` | 部分：必须显式传 `read_group`；代码明确不自动将 AXI ID 当 group。同一 outstanding CommandId 被拒绝，完整 AXI 映射未闭合 |
| 同 bank sense 顺序、跨 bank 并行 | `DeviceDriver::prior_sense`、bank ticket；`docs/MECHANISM_ACCEPTANCE_ZH.md` | 定向主路径与独立事件判据已有证据；任意调度交错不能据此全称通过 |
| 双页缓冲和热命中旁路 | cache overlay、`DeviceDriver::try_cache`；独立两槽参考 | 基本机制有证据；FIFO 是所选解释，不能声称规范唯一强制 FIFO；命中延迟和替换并发仍是实现选择 |
| Regular/Batch 调度 | `ReadDispatchWindow::accept`、HostDriver tails | 部分且有歧义：当前 B 立即关闭窗口；R R B B R 得到 [R R B] [B]。代码自行标为 chosen interpretation，非完整规范结论 |
| MOCS 和反馈背压 | CommandAdmission、RX/TX buffer、capacity boundary 参考 | 解码后合法容量、饱和与释放有证据；不等同完整 CSR 及 AXI/UCIe credit 状态机 |
| Host Channel/物理地址映射 | RoundRobinInterleaver、ReferenceAddressLayout、CapacityManager | 独立坐标/聚合测试已有证据；通用交错模型不等于所有产品位域与多 AXI port 组合 |
| Core Channel 数据移动 | `scripts/prepare_eventlab.py` 的 `core_transfer` | 有限共享资源可用；0 速率仍表示理想 Core。bank 持有至搬运结束及半双工 FIFO 是假设，不能算规范唯一设备行为 |
| 初始写入、擦除、组装、写 ACK | WritePath、BlockWriteOrder、assembly timeout；协议与 deadline 差分 | 相关子集有验证。只读阶段仍需合法初始化，不能把未完成写入当可读数据 |
| Pending 读取与未写数据 | `ReadPath::observe` | 有转发/缺片/未写错误处理；ordered Pending 明确抛 LIMIT-READ-001，不是全部混合语义 |
| read burst / Scratchpad | `ReadPath::submit` 显式拒绝非 64B；无完整 Scratchpad 主路径证据 | 可选项可以在产品 profile 中禁用。不能先宣告支持、运行时再近似或忽略 |
| AoU/UCIe 实际传输 | `aou_hbf_wire.hpp`、`aou_link.hpp`、UCIe lifetime 参考 | 有编码和有界生命周期子集；未闭合完整 flit/CRC/重试/握手/逐拍传输，不能用聚合服务字节声称线级正确 |
| CSR/reset、ECC、掉电、retirement | 多份 `*_REVIEW.md` | 部分功能模型和定向独立验证，不是完整设备实现。本阶段不再扩展 |
| 电气、训练、封装、热保护、BIST、安全操作 | 当前缺少完整实现/验收证据 | 不属于本阶段正常只读抽象；不能声称完整 OCP 产品合规 |

## 两个直接影响正常读取的发现

1. `vendor/EventLab/include/hbf_eventlab/host/workload.hpp` 默认 `TailBatch`；`host_input.cpp` 会给每个父请求/通道的最后一个读命令加 Batch hint。因此“正常读”不能误写成默认全 Regular。读窗口计时、分组和 QD 曲线均可能受此影响。
2. Table 8 将 Batch Read 放在 ARUSER[2]，同表 Reserved 范围又包含 [2]；§5.3.2.2 提到 bit 0，且文字与示例没有唯一确定连续 B 的分组。应记录规范歧义及所选解释，不能把解释写成已证实规范。`aou_hbf_wire.hpp` 保存 user 字段本身不证明正确映射成主路径 ReadHint。

## 只读产品 profile 的验收顺序

先冻结 OCP normal-read 子集：已初始化媒体、无故障注入、64B 非 burst Flash IO、Scratchpad 不支持；选定 channel/die/bank 与地址映射、合法 MOCS、cache 数量、有限队列/Core、聚合链路版本。每个命令使用唯一 outstanding AXI ID 是允许声明的工作负载限制，但不能借此宣称已覆盖同 ID 重用/多 outstanding。

优先关闭以下主路径缺口，不继续增加故障清单：

1. 外部请求字段到内部命令的明确映射：ID/order group、Regular/Batch、地址和返回状态。若暂选 all_regular，应在实际入口设置并由轨迹证明，不能只写在文档中；Batch 另作有歧义的配置。
2. 在同一主路径串起准入、cache hit/miss、sense 排队、Core 搬运、TX 背压、响应交付和 credit 回收。现有各探针的 PASS 不自动组成这条链路的 PASS。
3. 能力声明与实现一致：所有未支持的 optional 输入拒绝，所有 profile 数值记录来源；MOCS 是命令数而非父页面 QD。
4. 对尚未由规范唯一确定的 Core/bank 重叠、cache 策略和链路开销保留模型身份与敏感性边界。协议验收过关仍不等于时序校准过关。

已有强证据的粒度、两槽缓存、顺序和容量机制应复用；新增检查只针对上述具体断点，避免按历史测试总数衡量符合性。

原始规范：https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/
主要核对章节：§4.6、§5.2.4/Table 8、§5.3、§5.4、§5.9.2；传输剩余范围见 `UCIE_LIFETIME_REVIEW.md`。
`performance_ready=false`；本审查既不拟合时间参数，也不宣告 HAVEN 复现或 OCP 认证。
