# Core 依赖与复现缺口（2026-12-08）

本轮为文件盘点、静态审阅及五项纯 CPU 契约检查。没有运行新 GPU 实验、完整 CTest、构建或远端检查；不把历史报告视为本轮重新验收。所有原文件保持原位。清单中的 external-artifact 是后续存储建议，不是删除或立即 git rm 指令；已跟踪的原始证据可能是现有测试的直接依赖，总集成不得先移走再补链接。

<a id="cpu"></a>
## 当前源码可执行的最小检查

在 anns-hbf-sim 根目录可运行以下五项；本轮以 `python3 -B` 实际运行，全部 exit 0，输出见 minimal-checks.json。`-B` 防止写原目录的 pycache。

```sh
python3 -B tests/payload_model_contract.py
python3 -B tests/payload_launch_contract.py
python3 -B tests/payload_resources_contract.py
python3 -B tests/resource_probe_contract.py
python3 -B tests/anns_live_contract.py
```

仅覆盖合成调度/缓存 oracle、资源守恒、协议 hash 与负例，不验证真实服务时间。另对 296 个 Python 文件做 AST parse（不导入、不执行）；结果见 syntax-check.json。

完整 CPU 构建入口是 README 的 bootstrap → CMake → CTest。需要 Python3、Git、CMake>=3.20、C++20；vendor 不进入 Git。当前本地 EventLab/HBXim/FlashLab/SlugLab HEAD 分别与 pins.json 的 be69dfa0…、5a350257…、8ab183cc…、696cc841…一致；未重新 fetch、未完整审核 vendor 工作树。前两者是构建依赖，后两者是审计参考。CI 配置为 `.github/workflows/correctness.yml`，不是 ci.yml；本轮未查看远端 CI 状态。

完整重建会写文件，属于总集成后独立验证，当前限定盘点未执行。建议新输出目录及 CHECK 模式：

```sh
python3 bootstrap.py
cmake -S . -B NEW_BUILD -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON -DANNS_FCFS_INDEX=CHECK -DANNS_DEVICE_INDEX=CHECK -DANNS_PAGE_INDEX=CHECK
cmake --build NEW_BUILD -j 4
ctest --test-dir NEW_BUILD --output-on-failure
```

注意 CMake 中 page_candidate_small 的输出位于源码树内，不能在本次只读审计中直接跑全套测试。requirements-faiss.txt 固定 faiss-cpu==1.16.0；GPU Python 环境并不由该文件完整定义。

## 四个既有 tracked 修改与 448 个 untracked

基准 git-status-before.txt 有且仅有 4 个 ` M` 与 448 个 `??`，全部逐文件进入 manifest，无遗漏；status 字段保留原有归属。没有覆盖、暂存或提交。

| 修改 | 作用与提交依赖 |
|---|---|
| CMakeLists.txt | 新增 ANNS_PAGE_INDEX、graph_page_server、resident_memory_probe 及页面/驻留/PQ/资源契约；必须同时带上对应 src 与 tests 文件 |
| scripts/prepare_eventlab.py | 无条件载入 page_profile_overlay.py，满足条件时载入 page_read_index_overlay.py；两个当前未跟踪脚本缺一会破坏配置 |
| src/online_hbm.hpp | PAGE_PROFILE 可选 host steady_clock 统计；issue_wall_seconds 是模拟器实现成本，不是 HBM 服务延迟 |
| README.md | 新增 architecture/page clock/resident/live/PQ 文档入口并修正性能门描述；依赖所链接文档与相关冻结协议/证据 |

完整 diff 为 +105/-2；本轮仅审阅。所有清单 source 为 Ongoing-Idea 相对路径；原 anns-hbf-sim 文件的 target 保持仓库原路径。DEPENDENCIES.md 锚点是本 workstream 文件内的依赖组，不是项目根路径。

<a id="gpu"></a>
## 依赖远端数据的 GPU 入口

`gpu/cagra_*.py` 使用 cuvs，其他 GPU 代码使用 CuPy、NumPy、CUDA nvcc；本地完整可安装的 GPU 环境锁未在当前主入口提供。归档内环境记录可以约束历史版本，但不能自动替代安装配方。Nsight Systems/Compute、Compute Sanitizer 是诊断工具依赖；计数器权限受限的旧证据不可称为成功 profiler 验收。

`scripts/block_pq_device_acceptance.py` 硬编码 `/tmp/anns-cagra-closure-20261202`，读取 `/home/kec23008/quake/data/sift/`；`scripts/block_pq_device_nsys.py` 使用相同路径。当前机器没有这些实际数据入口，远端是否仍存在未检查。需要总集成取得/定位 SIFT base/query/GT、冻结 CAGRA 图、布局 order、PQ codebook/codes/train IDs、数据 hash、cuVS 构图版本和参数，然后参数化路径；不能用重新构建的不同图静默替代旧图。

`gpu/evidence/block-pq-v1/raw-evidence.tgz` 含 train-ids.npy、centroids.npy、codes.npy 和 block-packed/order.npy；block-sift-v2 archive 也有布局 order。这些是已存在的归档依赖，不应误报为全部缺失。CAGRA SIFT archive 有 inputs.npz，但本轮仅列成员，未证明它包含完整 SIFT1M 数据或完整冻结图。13 个 tgz 的成员清点见 archive-contents-audit.json，未解包、未逐成员验 hash。

block-pq-device-v1 的有效 profiler 对是 nsys-old-gpupq 与 nsys-device。nsys-old 使用 CPU PQ，清单标 invalid-not-default；不能因错误实验而丢失说明或原件。当前 wrapper 的新增输入 guards 晚于主计时；冻结 source/block_pq_device_measured.py 必须保留。

<a id="resident"></a>
## Resident/live 归档回放链

`docs/ANNS_LIVE_V1_20261203.md` 的统一入口需 resident-b2-warmdiag/results、resident-c3-acceptance-cycles/frozen-model.json、resident-c2-warmdiag/frozen-model.json、resident-c4-acceptance/records.json；原命令使用 `/home/kec23008/miniconda3/envs/gpu-anns/bin/python`。这不是 clone 后直接可运行的相对入口。

B2/C2 与 C3 归档均本地存在；B2 archive 有 1748 个成员、约 170.7 MB 解包量，C3 archive 有 90 个成员。应在总集成的独立 artifact 目录建立精确解包路径映射、验证内部源码锁/数据身份，再运行历史回放。不能把“硬编码路径不存在”解释成“全部历史轨迹丢失”。详细绝对路径引用见 absolute-path-references.json；local exists 只表示本机存在，不证明远端存亡或完整性。

<a id="calibration"></a>
## 只能审阅旧证据的校准边界

- `docs/NORMAL_READ_FREEZE_ZH.md` 与 `calibration/normal-read-v1/profile.json`：HAVEN 近存重排目标与 CUDA 分页是不同部署。接口/媒体/本地计算的未定参数不能填零或无限；15 个读图点已经看过，非新盲集。
- `calibration/3dfpim-source-audit-v1/README.md`、`3dfpim-receipt-v1/README.md`：旧审计记录 donor bd17a3a… 缺 tech_params/config/parasitic.cfg 等六个生成文件，模板有 15 个 placeholder。Linux 构建成功不等于数值可执行。HAVEN 修改、NeuroSim 版本及外围集成仍无充分来源；本轮未联网重新调查其公开状态。
- C3 ANNS 曲线通过，但独立机制验证失败；C5 status.json 明确 hardware_accepted=false、physical_outstanding_limit=null。354 个配置的正确性检查不能识别物理事务容量。
- live-v1 旧报告：72 配置的 12 个分组仅 2 组过计时门，多 CTA 反例仅覆盖 1/354；不能把 ANNS 同图回归当成独立时序验收。
- 原 random-window 5% 门失败证据和后续修正分开保留；后续内部测试不是外部 HBM/HBF 校准。
- block-PQ device 延迟是 A6000 GDDR6 上的软件 E2E；rounds 与 dependent batches 不同，减少批次不等于减少扩展节点轮数。当前最新 CUDA 分页未与所有协议/故障/HBM/cache 模块联合验收。

## 许可证与总集成处理

根 LICENSE/NOTICE/THIRD_PARTY_NOTICES.md 保留；项目源码 Apache-2.0，EventLab Apache-2.0、HBXim MIT 是现有 notices 的声明，本地各 LICENSE 文件存在。第三方 checkout 不复制、不按项目许可证重新授权。独立旧审计目录不含自己的 LICENSE；其源文件迁入历史区域前应保留出处并核对项目作者归属，不能靠目录位置推断授权。数据授权与 SIFT 再分发条件本轮未核实，原始数据默认外置。

CONTRIBUTING.md 禁止提交机器日志、第三方 checkout、二进制和私密数据。原始 .log、profiler、二进制、压缩包、全量 trace 统一建议 external-artifact；必要的小型 JSON 审计、报告、协议和源码保留。已有 tracked 的原始数据不得因本清单被直接移除。CI 直接校验多个 calibration/SHA256SUMS 并读取历史结果，若未来外置这些 tracked 文件，必须先增加 artifact 获取/验证步骤并验证干净 checkout；当前任务未做此结构变更。

.gitignore 的 *.log/results/ 会隐藏历史证据。总集成应按显式清单处理，不全局撤销 ignore。archive-invalid 表示历史错误输入/错误配置的说明，不表示所有负结果无效。external-artifact 也可携带 invalid-not-default；读取 status/reason 才能确定能否用于默认结论。
