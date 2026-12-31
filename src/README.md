# src/：当前模拟器与设计实现

本目录是主检出的活代码。实验运行会把当时的副本冻进 `experiments/E*/results/*/raw/source/`。改这里不会改写那些快照；反过来，也不要用快照覆盖本目录。

分类只帮助阅读。构建仍以根目录 `CMakeLists.txt` 为准，文件保持扁平，避免打断现有 include 与复现命令。

更完整的入口见 [docs/MAP.md](../docs/MAP.md)。设计版本见 [docs/DESIGN_LINEAGE.md](../docs/DESIGN_LINEAGE.md)。

## 当前正式路径

| 用途 | 文件 | 构建目标 |
|---|---|---|
| 详细 HBF 读 | `hbf_detailed_read.cpp`、`sg3_read_main.cpp`、`sg3_read_service.hpp` | `hbf_detailed_read`、库 `sg3_read_service` |
| SG3 配置 | `sg3_profile.hpp`、`sg3_limits.hpp`、`sg3_mailbox.hpp` | 被读服务与 ANNS 回放共用 |
| ANNS 接到 SG3 | `anns_sg3_replay.cpp` | `anns_sg3_replay` |
| 滚动页服务 | `rolling_page_server.cpp` | `rolling_page_server` |
| GPU 读侧 FTL | `gpu_ftl.cu`、`gpu_ftl.hpp`、`gpu_ftl_ack.cu` | 合同测试 `gpu_ftl_contract` |
| 维护与刷新 | `gpu_maintenance.cu`、`gpu_maintenance.hpp`、`gpu_maintenance_trace.cu`、`sg3_refresh.hpp` | 合同测试 `gpu_maintenance_contract`、`sg3_refresh_contract` |
| NAND / MQSim | `nand_read.hpp`、`mqsim_nand.cpp`、`mqsim_nand.hpp`、`mqsim_nand_probe.cpp` | `mqsim_nand_probe`；E061 使用 |

`rolling_page_server.cpp` 同时承担页服务、FTL 合同和多组介质健康测试，是当前最大的设计实现文件。新的 ANNS 调度实验多数在实验目录里写驱动，再调用这些目标或它们的归档二进制。

## 模拟器核心与适配

| 主题 | 文件 |
|---|---|
| 早期闭环与图页服务 | `anns_loop.cpp`（256×32 功能夹具，不是论文 ANNS 主路径）、`graph_page_server.cpp` |
| HBM | `online_hbm.hpp`、`bank_hbm.hpp`、`bank_adapter.hpp`、`hbm_contract.cpp` |
| 页生命周期 | `versioned_pages.hpp`、`eventlab_page_group.hpp`、`eventlab_page_writeback.hpp`、`hbf_page_io_gate.hpp` |
| 复位与恢复 | `reset_device.hpp`、`read_recovery.hpp` |
| 链路 | `aou_hbf_wire.hpp`、`aou_link.hpp`、`ucie_lifetime.hpp` |
| 介质健康模型 | `hbf_refresh_pool.hpp`、`hbf_retention_calendar.hpp`、`hbf_stack_thermal.hpp`、`hbf_thermal_admission.hpp`、`hbf_thermal_feedback.hpp`、`hbf_wordline_disturb.hpp` |
| 其他 | `strict_decimal.hpp`、`haven_compute.hpp`、`haven_input.hpp`、`haven_payload.hpp` |

HAVEN 相关文件属于早期功能适配，不是当前 ANNS 主路径。

## 探针与合同程序

`*_probe.cpp` 与 `*_contract.cpp` 是机制检查入口，由 CTest 调用。它们验证协议、复位、链路、缓存、HAVEN 或 HBM 边界，不单独构成 ANNS 系统设计版本。

新增模拟器行为时，按仓库惯例补合同测试和负向测试。不要靠删测试把缺失门槛改成通过。

## 不在本目录的设计代码

| 位置 | 内容 |
|---|---|
| `experiments/E0xx_*/code/` | 该版设计的驱动、计价、回放、作图 |
| `experiments/E0xx_*/results/*/raw/source/` | 某次运行冻结的源码 |
| `gpu/` | CUDA 搜索与功能夹具 |
| `examples/anns-fast/` | 已降级的快速模型 |
| 2b70 工作树的 `src/` | 刷新/维护旁支实现，含 `r2_*` 等主检出没有的文件 |

## 修改约定

1. 协议与时序改本目录，并保持 EventLab 为唯一正式 HBF 时钟。
2. 只影响某一实验的策略，优先放在该实验 `code/`。
3. 不要为了目录整齐而移动本目录文件。实验 README、CMake 和冻结快照都按现路径引用。
4. 2b70 的源码变更不会自动出现在主检出。合并前先对编号和文件清单。
