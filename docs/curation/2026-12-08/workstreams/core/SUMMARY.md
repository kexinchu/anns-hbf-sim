# Core 文件盘点完成（2026-12-08）

只在本 workstream 目录写入交付；未移动、删除、修改原文件，未 git add/commit/push，未跑 GPU 实验。已读 PLAN.md、inventory.json 与 git-status-before.txt。

逐文件清单共 **9,894 个文件，395,880,918 bytes（377.54 MiB）**；每行均是实际普通文件并记录 SHA256。最终重新读取全部文件复核 hash，变化/缺失 0；无重复 source。所有原仓库文件 target 保持原相对路径。

| 动作 | 文件数 | bytes |
|---|---:|---:|
| keep-evidence | 2,235 | 8,760,041 |
| keep-code | 597 | 2,120,403 |
| external-artifact | 7,048 | 384,992,383 |
| archive-invalid | 14 | 8,091 |

直接 Git 候选 keep-code + keep-evidence + archive-invalid 共 2,846 个文件、10,888,535 bytes。这不是本轮新增文件数，更不是建议把已跟踪内容重新复制一遍。7,048 个外部工件保留原位，artifact_target 仅为拟议位置；无工件被复制。

| 来源 | 文件数 | bytes |
|---|---:|---:|
| anns-hbf-sim/ | 9,432 | 290,166,568 |
| anns-simulator-audit-2026-11-22/ | 461 | 105,701,803 |
| HBF-ANNS-Simulator_ARCH.md | 1 | 12,547 |

## 优先保留与排除

- 当前 src/tests/gpu/scripts、CMake、固定依赖 pins、协议与机器可读状态；冻结实验 source 即使相同也保留出处。
- README、架构、页面生命周期/统一时钟、C3–C5、live-v1、block-PQ device 报告与精简结果；负收益和校准失败是有效研究证据，不按结果好坏淘汰。
- 旧 audit 的 461 个文件保留独立历史路径 `experiments/core-history/anns-simulator-audit-2026-11-22/`，顶层 ARCH 文档映射到 `docs/history/HBF-ANNS-Simulator_ARCH.md`。均未实际迁入。
- 原始 trace/逐运行输出、机器日志、压缩包、索引/数组、profiler、二进制默认外置；>=10 MiB 的所有文件均外置。小型合并报告/必要审计留 Git。
- build*/vendor/.git/cache 不逐文件遍历/hash；本次 curation、后续 experiments/artifacts/manifests 与 scripts/curation 排除在归属范围。详见 exclusions.json；没有删除任何项目。
- explicit invalid/incomplete 与错误 CPU-PQ profiler 有明确原因，不进默认结果。正常的失败门槛/负例仍保留为有效失败证据，未误标为实验作废。

## 既有修改和依赖闭包

git-status-before.txt 的 4 tracked 修改与 448 untracked 全部覆盖，无漏项，逐文件 status 标明归属。CMake 的新增目标和契约、prepare_eventlab 的两个新增 overlay、README 的新增链接不能只提交其中四个 tracked 文件。具体闭包和逐项解释见 DEPENDENCIES.md。原始 git diff +105/-2 未修改。

## 本轮实际检查及语义边界

- 实际重新验 hash：9,894/9,894，0 变化；五个纯 CPU 契约 exit 0；296 个 Python AST parse 通过。日志见 verification.json、minimal-checks.json、syntax-check.json。
- 13 个 GPU tgz 仅列成员检查，未解包；存在源码/PQ 数组/布局和 B2 回放记录，不能笼统称所有数据丢失。完整 SIFT1M/冻结图及环境的可复现链尚未确认。
- 旧证据：C5 hardware_accepted=false，物理容量 null；live-v1 独立缓存和争用计时失败；同图回归不能覆盖这些失败。HAVEN/3D-FPIM 缺参数/集成资料的旧审计未重新联网核实。
- A6000 是 GDDR6；真实 CUDA 软件 E2E、模拟器墙钟和模型服务时间分开。分页 device-v1 没有与所有协议、故障、HBM/cache 路径联合验收。
- 未运行全库 CTest、CMake 构建、新 GPU 观测或远端 CI/数据检查；总集成同时启动的独立构建不归本报告验收。

## 交接阻塞

盘点交付无阻塞。完全复现仍需：参数化远端临时路径、确认冻结 SIFT/CAGRA/PQ 输入及 GPU 环境、还原 B2/C3/C4 归档映射、保留 CI 的历史证据依赖、确认数据再分发许可。第三方依赖必须保留原许可证，旧审计源代码迁入前核对归属。硬件校准阻断不能由归档操作解决。所有外部工件地址目前为计划位置，无伪下载链接。
