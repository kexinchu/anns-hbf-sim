# E028 交接

工作树基线为 c58dd196480cca6343c08d92487a59fa3953a584。先读[实验说明](README.md)、[完整结果](analysis/tables.md)、[优化方法总表](../../docs/anns-optimizations/README.md)和[当前项目状态](../../PROJECT.md)。原工作树已有大量未提交的代码、标定文件及数据，保留原状。分支版本号无法单独恢复数据和所有代码。

## 责任与复核

- T089 bank28 编写独立 FIFO 控制器、连续速率传输队列和控制器测试。[交接](handoff-bank.md)列出编译、测试及同 E020 逐事件对照。常规 UBSan 编译曾触及 100 MiB 限额，改用低内存 trap 编译，通过检测。旧日志保留。
- T090 gpu28 编写位平面格式、区间下界、合并掩码、补读命令及精排内核。参见[交接](handoff-gpu.md)和[原始计时](results/gpu-001/raw/timing.csv)。协调者代测该项中的组调度微基准。使用同一 GPU 文件锁，分时执行，没有同时占用。两次启动预检退出 1，均已修正，原始失败记录保留。第三次预检和两次正式 GPU 运行均退出 0。
- T091 verify28 复核输入、GPU 结果、回放时钟语义和账单。其独立实现、核对范围及限制见[复核报告](verification/handoff-review.md)。该复核未使用 H200 或 HBF 真机。
- T092 协调者集成 E028 的快速路径、反馈调度、计费、表图、项目归档和总览。控制器扩展由本实验独立编译，未改变已冻结的 E020–027 结果，未接管其他 EventLab 或故障注入路径。

## 运行地图

| 运行清单 | 归档内容 |
|---|---|
| [dispatch-001](results/dispatch-001/run.json) | 合成完成队列和两核 CUDA Graph 调度。本机 15 轮，每轮 128 次，三轮预热另存 |
| [smoke-001](results/smoke-001/run.json)、[002](results/smoke-002/run.json)、[003](results/smoke-003/run.json) | 源表达式替换歧义、缺少内核、首批预检通过 |
| [gpu-001](results/gpu-001/run.json)、[gpu-hot-001](results/gpu-hot-001/run.json) | 真实页顺序与向量、热集代价。显存内为实际重编码夹具，HBF 时钟另行回放，夹具磁盘读取和静态格式变换不计入端到端 |
| [base-001](results/base-001/run.json) | 原范围路径三种缓存槽数，和 E027 对齐。旧快照中基线批表的 refs 是未启用的补读计数，使用主表改进后的统一字段 |
| [cold-001](results/cold-001/run.json) | 仅冷测投影的 35 点及基线，用于敏感性对照 |
| [grid-001](results/grid-001/run.json) | 计入热集、冷测和分组费用的正式表，各批各阶段的局部时间、两遍独立统计、汇总 |
| [diag-001](results/diag-001/run.json) | 512 B 在五组 G 下分别关缓存、单槽、强制补读命中、双槽免费反馈 |
| [selected-001](results/selected-001/run.json) | 对正式表达标范围内 QPS、实际有效带宽和补读命中率最好的配置补齐上述对照，另对其余前缀做 G=65,536 的强制命中诊断 |

每条 run.json 都有实际命令、运行环境、时间、退出状态、脚本和数据指纹。[GPU 快照](configs/gpu-versions)及[时钟快照](configs/versions)区分预检和正式版本。重放前以清单哈希核对快照。GPU 原始 posting 文件沿用 E004 的输入清单及本机文件属性，未把几十 GiB 的原件复制进本目录。运行期间读取本地数据出现吞吐波动，阶段计时在完成载入、同步和预热后才开始。

## 复现补充

从根目录执行[复现步骤](README.md#reproduction)，只做 GPU 核查时参见 T090，检查时钟时参见 T089 与 T091。E028 在 repo 根目录运行，CPU 用 .venv/bin/python。重跑 GPU 需要先加载 experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh，GPU 锁为 build/laion-ivf/scale/data/30m.gpu.lock。调度微基准与 CPU 回放分别由 record.py 对 GPU 锁和 /tmp/anns-e028-sim.lock 取独占锁。设备级模拟只需 CPU。

初次执行 analysis/report.py cold-001 时，脚本把一次范围基线的零跨批命中误作所有重放的恒等式，断言失败。整段反馈时晚发补读可让小部分页面跨批保留。现已按“初读减初读命中，加补读减补读命中”核对感测次数，补读命中率仍只除以补读数。原始输出未修改。

## 继续研究的门槛

先按[各档可承担的判断时间](analysis/tables.md)筛选低成本下界，并检查 GPU 能否在第三个同 bank 不同页感测前发布补读。分段回传只在完成这些判断仍比一次读快时有意义。建议保留原连续范围作保护性回退。逐组完整 CUDA 执行的实际占用率、硬件命令合并与在途名额、槽替换策略、缓存锁存端口及 H200 指令吞吐均需实机核验。

首次严格元数据检查因五个章节使用中文标题而未识别。已将这些标题调整为项目标准格式，另列复核范围。
