# ANNS HBF Simulator

**先看 [仓库地图](docs/MAP.md)。** 当前模拟器、各版系统设计、冻结实验和论文分开放。设计版本与两个工作树的编号冲突见 [设计谱系](docs/DESIGN_LINEAGE.md)。`src/` 文件分类见 [src/README.md](src/README.md)。

**全局只采用一个 HBF 时序模型，即 EventLab 详细协议模型。** [E036 正常读验证](experiments/E036_detailed-hbf-p0/README.md)覆盖正常读的事件和资源约束。沿 Host、Device、bank、Core 和返回链路检查每条命令。硬件时延、吞吐和 P99 仍待实测校准。

[E061 NAND 读介质与 MQSim](experiments/E061_nand-mqsim/README.md)在 EventLab 详细时钟上接入固定版本的 MQSim 读延迟和多平面命令选择。沿用 E039 普通列表、GPU FTL 命令和计费，八路独立感测、2 µs 合并为 **39,824.50 模拟 QPS**，严格同 bank 为 10,800.66，单 die 同时一条多平面命令为 9,438.44。[完整敏感性](experiments/E061_nand-mqsim/analysis/matrix-001/sensitivity.svg) · [事件和结果独审](experiments/E061_nand-mqsim/verification/review.md)。限无后台维护的只读窗口，尚无硬件校准。

[E037 复核单栈 3 TB/s](experiments/E037_hbf-sg3-validation/coordinator/README.md)在固定 512 GiB 容量下检验了 SK hynix 论文的假设。192 GB/s 档、每模块 32 MiB 的连续冷读整窗为 **3.0344 TB/s**，同一窗口 188 GB/s 档为 **2.9719 TB/s**，延长到每模块 160 MiB 才在该测试点达到 **3.000631 TB/s**。若要求同 bank 未命中互斥，增量仅 **0.5155 TB/s**。这些结果适用于特定架构和流量。原默认参数保持不变。[对照图](experiments/E037_hbf-sg3-validation/coordinator/comparison.svg) · [执行证据](experiments/E037_hbf-sg3-validation/README.md) · [独立审查](experiments/E037_hbf-sg3-validation/verification/review.md) · [E037 离线包](experiments/E037_hbf-sg3-validation/coordinator/e037-read-checks.zip)

[E040 并行度、接口和动态刷新](experiments/E040_sg3-sustain/README.md) 复核 38k 的适用边界。原设计增加 GPU 读保护费用后为 **38,262.98 / 38,250.09 QPS**。每 bank 只有四路独立感测时合并约 30.31k。在假定的每百万次读触发维护、8 MiB 群组逐轮让读下，前台约 25.77k，计至排空约 15.91k。[逐遍账单](experiments/E040_sg3-sustain/analysis/result-002/summary.csv) · [独立复核](experiments/E040_sg3-sustain/verification/review.md)

[E039 在线 GPU 只读 FTL](experiments/E039_gpu-ftl-sg3/README.md) 将目录扫描、排序、逐页 SQ 和 ACK 校验移至 GPU。原 93/38、100 页切分、B64/W2 在 2 µs 独立 plane 下，无历史排序表的两遍为 **38,513.61 / 38,498.47 QPS**。严格同 bank 的同设计原序对照合并 **10,681.04 QPS**。这些是分项外推和详细读模拟的条件结果。[时钟复算](experiments/E039_gpu-ftl-sg3/analysis/result-001/summary.csv) · [控制链和复现](experiments/E039_gpu-ftl-sg3/code/README.md) · [独立复审](experiments/E039_gpu-ftl-sg3/verification/review.md)

[E038 回放原 38k ANNS 设计](experiments/E038_anns-sg3-replay/README.md)。固定 LAION 30M、B64/W2、原 GPU 页序及计费，在 SK hynix 架构假设下，2 µs 独立 plane 的两遍是 **37,927.70 / 38,041.01 QPS**。仅一遍达到 38k。按同 bank 未命中互斥，合并吞吐为 **10,651.78 QPS**。整页调度使用 EventLab 资源，逐页对照覆盖抽样，GPU 使用存档计时。[六组敏感性](experiments/E038_anns-sg3-replay/analysis/matrix-001/sensitivity.svg) · [逐遍数据](experiments/E038_anns-sg3-replay/analysis/matrix-001/summary.csv) · [审核](experiments/E038_anns-sg3-replay/verification/review.md)

[下载 E036 离线复核包](docs/research/hbf-accuracy-20261223/e036-event-checks.zip)后，在解压出的 `E036` 目录执行 `python3 -B -S check.py`。仅需 Python 3.11 以上版本。它检查独立用例的原始事件，并从已保存的工作量分布复算 324 组必要条件。[复核范围与本地数据依赖](docs/research/hbf-accuracy-20261223/integration.md) · [条件分区图](experiments/E036_detailed-hbf-p0/figures/necessary-region.svg)

| 需要核对的内容 | 入口 |
|---|---|
| 单栈 3 TB/s 能否达到，无样机时如何验证 | [原始配置诊断与分阶段计划](docs/research/hbf-external-calibration-20261223/README.md) · [厂商、论文与模拟器证据](docs/research/hbf-external-calibration-20261223/sources.md) |
| 详细协议正常读、资源占用与命令信用 | [E036 复现步骤与原始事件](experiments/E036_detailed-hbf-p0/README.md) · [独立审核](experiments/E036_detailed-hbf-p0/verification/review.md) |
| 38k 路径中的 CPU 往返与 GPU 侧 FTL | [源码复盘与修改顺序](docs/research/hbf-gpu-ftl-audit-20261224/README.md) · [原始计费复算](docs/research/hbf-gpu-ftl-audit-20261224/evidence.json) |
| 页服务、FTL、GPU 消费和其他验证范围 | [验收边界](docs/ACCEPTANCE.md) · [架构与证据](docs/SIMULATOR_ARCHITECTURE_ZH.md) |
| 历史 ANNS 快速性能模型 | [Example，默认关闭](examples/anns-fast/README.md) · [旧优化对照](docs/anns-optimizations/README.md) · [调整前的准确性复盘](docs/research/hbf-accuracy-20261223/README.md) |

[研究资产与复现索引](docs/RESEARCH_ASSETS.md)：按模拟器、布局、GPU执行、预取和基线整理冻结代码与证据；大型原件保留在本地工件区，依赖缺口与验收范围单列。

当前整体设计、执行路径与证据边界见 [框架说明与汇报讲稿（2026-12-03）](docs/SIMULATOR_ARCHITECTURE_ZH.md)。下方按时间积累的模块说明包含历史阶段；请勿把所有路径的能力合并解读为已经验收的单一硬件模型。

A correctness-first research scaffold for ANNS across GPU, HBM and HBF.
**Experimental software: not an OCP-certified implementation, not a calibrated
hardware predictor. Hardware performance claims remain gated.** Explicitly labeled
native GPU benchmarks and simulator-runtime diagnostics are available; they do not
qualify simulated HBM/HBF performance. EventLab GPU computation
is a synthetic resource with CPU-side payload checks. The separate A6000 functional
path executes real CUDA distance/top-k and event-gated page lifetimes; it does not
calibrate HBM/HBF. The optional integrated CUDA target now follows EventLab
Host/Device command responses; it does not model serialized AXI/UCIe packets.

See [versioned page lifecycle acceptance](docs/PAGE_LIFECYCLE_REVIEW.md) for
finite frames, refresh/read races, writeback failure and die isolation evidence.

See [writeback token/epoch and EventLab review](docs/WIRE_ACK_REVIEW.md) for the
current integration scope and remaining gates.

See [multichannel groups and joint recovery/CUDA review](docs/MULTICHANNEL_REVIEW.md)
for the complete-group API and combined fault/race validation scope.

See [Host execution optimization review](docs/FCFS_EXECUTION_REVIEW.md) for FCFS
index equivalence, negative tests, and high-QD diagnostic coverage. This improves
simulator execution efficiency only; external timing calibration remains gated.

See [page-runtime optimization and unified clock](docs/PAGE_RUNTIME_UNIFIED_CLOCK_20261202.md)
for the frozen SIFT1M page replay, ordered read/response directories, real CUDA
consumption timing and the explicit GPU/HBM overlap approximation. Simulator wall
time and modeled service time are separate domains, not interchangeable QPS.

See [resident A/B comparison and C acceptance](docs/RESIDENT_AB_C_ACCEPTANCE_20261203.md)
for same-graph SIFT1M Recall–latency curves, separate GPU/end-to-end measurements,
Nsight evidence and the held-out resident-model rejection. C is not qualified for
hardware performance predictions, even where its fitted device intervals agree.

## Reproduce

Requires Python 3, Git, CMake >=3.20 and a C++20 compiler. No GPU required.

```sh
python3 -m pip install -r requirements-cpu.txt
python3 bootstrap.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

Pinned public dependencies are downloaded into ignored `vendor/`. No upstream
source is edited. The explicit EventLab overlay is generated into the build tree.
Run bootstrap again on older checkouts to fetch the pinned MQSim dependency.
The SG3 GPU SQ replay selects the NAND path with `--nand independent`,
`--nand conservative` or `--nand multiplane` before `--limits`. Omitting
the option preserves archived timings. See [the run instructions](experiments/E061_nand-mqsim/README.md).
Every differential/closed-loop run saves inputs, outputs and configuration in a
unique subdirectory of the build tree. Existing evidence is never overwritten.

### 正常读的最小复现

构建后，用同一条输入检查一页的两种合法读法。每行依次为十进制全局页号、起始 64 B 扇区号和扇区数。默认发独立命令。仅显式声明产品具有读 burst 能力并选择 burst 时，才会将同一行作为一条页内读命令。

```sh
build/hbf_detailed_read --help
printf '0 0 64\n' | build/hbf_detailed_read | tail -n 1
printf '0 0 64\n' | build/hbf_detailed_read --burst-cap 1 --mode burst | tail -n 1
ctest --test-dir build -R '^detailed_read_contract$' --output-on-failure --no-tests=error
```

预期分别发出 64 条和 1 条命令，两次均感测 1 页、交付 64 拍共 4,096 B 并排空。去掉 `tail` 可查看逐事件记录。每拍用地址对应的符号值核对，计时从初始化写入排空后开始。实际 GPU 地址流的 [20,000 页窗口](experiments/E036_detailed-hbf-p0/pressure/README.md)另行保存。

## Components and tests

- Independent Python protocol reference and C++ public-API probe: compare every
  command's admission, outstanding count, visible responses and payload tokens.
- Finite shared Core Channel: FIFO half-duplex serialization and propagation;
  read cache visibility follows page transfer completion.
- Online bounded HBM: FIFO per pseudo-channel, one burst in flight per lane,
  parallel independent lanes, atomic admission and one completion per parent.
- Serial and concurrent CPU IVF/rerank fixtures: independent top-k oracle,
  byte conservation, causal visibility, resource lifetime and fault mutations.
- Analytical resource checks and OCP configuration checks.

See [protocol and resource assumptions](docs/protocol-and-resources.md) and
[research acceptance gates](docs/ACCEPTANCE.md). The reference covers a declared
subset; it is not a complete executable OCP specification. Explicit P/D/T probe
actions control media completion, response delivery and timeout drainage; they
are test controls, not wire commands. Cache/order resource tests supplement the
protocol reference and are not a second complete protocol implementation.

## Scope that must not be hidden

HBM parallelism is across pseudo-channels, not a complete bank-level FR-FCFS
controller. Core transfer parameters are assumptions, not OCP-calibrated numbers.
Die-port contention, full AXI/UCIe, error recovery/ECC, thermal effects, GPU data
migration and held-out hardware calibration remain incomplete. Correct software
under these assumptions does not establish accurate device performance.

Normative reference: [OCP HBF v0.7.0, August 3, 2026](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/).

## Additional correctness modules

See [recovery/deadline/bank review](docs/RECOVERY_BANK_REVIEW.md). The new bank-level
controller is an isolated candidate with synthetic cycle timings; the production
ANNS fixture still uses the explicitly bounded PC-level model.

## Development

Use branches and pull requests; run all tests before merging. New behavior must
include a clause or explicit model assumption, a reference/analytical test, and a
negative test that fails when the behavior is broken. Never turn a missing gate
into PASS by deleting the test. CI retains failing-run artifacts as well.

Apache-2.0 for project-authored code. See [third-party notices](THIRD_PARTY_NOTICES.md).

### Bank adapter and read recovery policy

`anns_loop_bank` integrates the cycle-stepped bank backend into the same ANNS
functional dependency path. `read_recovery_probe` separately tests OCP read-error
host actions; it does **not** yet implement device ECC or transport retry metadata
through EventLab. See [the extension audit](docs/RECOVERY_BANK_REVIEW.md).
All timings remain uncalibrated and performance experiments remain disabled.

Reset/cancel and permanent-failure functional scope: [review](docs/RESET_CANCEL_REVIEW.md). Physical die reset and calibration remain open; performance stays disabled.

The [device reset review](docs/DEVICE_RESET_REVIEW.md) documents the standalone endpoint. The [full DeviceDriver review](docs/DRIVER_RESET_REVIEW.md) documents physical reset integration through actual links, queues, assembly, bank service and feedback, its independent tests and remaining OCP/model gaps. Performance remains disabled.

The [external reset review](docs/EXTERNAL_RESET_REVIEW.md) extends validation to post-recovery packets, request-ID reuse and distinct CSR reset profiles; all hardware/performance calibration gates remain closed.

The [AoU wire audit](docs/AOU_WIRE_REVIEW.md) adds a metadata-free HBF message path and records why Time Sync cannot replace a verified lower-link stale-packet isolation mechanism. The post-reset arbitrary-stale-byte blocker remains open.

UCIe lower-transport work: [retry ownership and FDI/reset audit](docs/UCIE_LIFETIME_REVIEW.md). This is a bounded decoded-event model; full wire/PHY conformance and performance remain gated.

External numeric audit: [OCP and paper alignment](calibration/external-alignment/README.md), including exposed source conflicts and uncalibrated timing differences.

Frozen paper-aligned topology, closed-loop QD/dependency sweeps, and calibration/validation boundaries: [component curves](calibration/paper-curves/README.md). Missing external curve data and invalid execution points remain explicit; performance stays gated.

- [可选 payload-v3 链路模型及长工作集验收边界](docs/LINK_PAYLOAD_V3_ZH.md)：保留 v2，校准与性能门仍关闭。

- [四条随机曲线的窗口诊断与机制验证](docs/RANDOM_WINDOW_DIAGNOSIS_ZH.md)：保留旧失败和 5% 判据，追加尾段仅作因果对照，校准门仍关闭。

- [HAVEN packed-candidate functional adapter](calibration/haven-functional-v1/README.md): cross-page candidate gathering and independent exact rerank checks; no NSP or timing-calibration claim.

- [Bounded HAVEN selection semantics](calibration/haven-selection-v1/README.md): explicit 256-entry multi-pass top-k policy, verified through 1024-candidate EventLab loops; not calibrated NSP timing.

- [Finite HAVEN stage resources](calibration/haven-pipeline-v1/README.md): explicit queue retention and shared-stage replay scheduling, independently checked against integer-tick execution; online media feedback remains incomplete.

- [Online EventLab media feedback](calibration/haven-online-v1/README.md): finite slot and page-QD admission now delays real media requests under downstream compute pressure; payload arithmetic and reset integration remain open.

- [Online real-byte candidate reranking](calibration/haven-online-payload-v1/README.md): live page completion gates byte reconstruction, distance computation, bounded selection and result egress; wrong-page payload faults are independently detected.

- [Transactional payload recovery and window accounting](calibration/haven-payload-state-v1/README.md): missing-page retry preserves uncommitted scores; explicit lifecycle and independent tick-oracle regressions. Calibration remains blocked.

- [Strict online payload oracle](calibration/haven-oracle-v1/README.md): rejects missing terminal evidence and invalid lifecycle/resource traces; invalidates stale success before reruns.

- [Explicit query/data and numeric policy](calibration/haven-numeric-v1/README.md): rational per-operation reference for noninteger binary32 vectors, with separate extreme-exponent and comparable-magnitude cases; not HAVEN arithmetic calibration.

- [External files through online EventLab](calibration/haven-files-v1/README.md): explicit packed byte format, live page completion gating and independent numeric/resource checks; shared query per candidate group and uncalibrated timing remain explicit.

- [Distinct concurrent queries](calibration/haven-batch-v1/README.md): explicit per-job query file mode, shared-candidate isolation and serialized/concurrent result equivalence; no performance acceptance.

- [CPU IVF-PQ to EventLab closure](calibration/haven-faiss-v1/README.md): real Faiss candidates, independent full-database distance checks and explicit low recall; synthetic correctness only, performance still gated.

- [GPU 搜索控制 B2 与 C2 验收：性能改善，硬件校准仍失败](docs/RESIDENT_B2_C2_20261203.md)

- [C3 初版实现与阻断记录（已由后续校准报告更新）](docs/RESIDENT_C3_PAYLOAD_20261203.md)

- [C3 校准恢复：ANNS 曲线通过，独立机制验证仍失败](docs/RESIDENT_C3_CALIBRATION_20261203.md)

[C4 kernel/cache 与 resident-warp 修正](docs/RESIDENT_C4_LAUNCH_20261203.md)：冻结 C3 系数，独立机制验证；HBM/HBF 性能结论仍关闭。

[C5 盲测协议与资源子模型](docs/RESIDENT_C5_BLIND_PROTOCOL_20261203.md)：CPU验证通过；GPU占用，硬件机制校准仍阻断。

[C5 开发与盲测结果](docs/RESIDENT_C5_VALIDATION_20261203.md)：354个盲测配置已完成；物理容量不可辨识、缓存首轮干扰及争用时间模型仍阻断校准。

## 驻留 ANNS 研究版入口

驻留 GPU 的执行研究使用 `scripts/research_anns_acceptance.py` 和 `calibration/live-v1/protocol.json`。该入口研究载荷地址、共享缓存及队列，不生成正式 HBF 时序。[实现、复现命令及失败证据](docs/ANNS_LIVE_V1_20261203.md)。同图回归通过，但独立缓存与争用计时盲测失败，HBM/HBF 性能结论仍关闭。原 [research-v1 契约](docs/RESEARCH_V1_ACCEPTANCE.md) 与 `_v1.py` 入口仅作历史回归。

[Starling 式完整块扩展与布局消融](docs/BLOCK_SIFT_V2.md)：同一 SIFT1M CAGRA 图、128 查询、两种页面格式，共 5120 条工作量记录。近似匹配 Recall 下完整块扩展未减少 rounds；只重排保留搜索语义并减少页面读取。无硬件加速声明。

[常驻 PQ 路由与块内剪枝](docs/BLOCK_PQ_V1.md)：保留只重排强基线，分开报告 rounds、页面读取、完整距离和 ADC 次数，以及同平台原型端到端延迟。k=1 缓解全块浪费，但尚未证明优于只重排＋PQ；HBF硬件性能结论仍关闭。

[GPU 页面控制器与 220 ms 实现开销审计](docs/BLOCK_PQ_DEVICE_V1.md)：候选、visited、frontier 和 PQ 路由移至 GPU；同图同查询差分通过。只重排＋PQ / 剪枝的平均软件延迟降至 25.80 / 22.67 ms；rounds 仍未减少，HBM/HBF 硬件性能结论仍关闭。
