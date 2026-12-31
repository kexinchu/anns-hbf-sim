# 怎样复核详细 HBF 模型

2026-12-23，E036，T125–127。**独立审核通过的范围是已初始化、无故障的正常读。** 两个关键结论分别来自事件核对和条件推导。它们可以支持对模拟机制的审查。硬件预测仍缺同配置实测误差。

| 审稿人要验证的问题 | 可复核的事实 | 范围 |
|---|---|---|
| 哪些资源真正限制读完成 | [介质与回传对照](../../../experiments/E036_detailed-hbf-p0/README.md#results)改变同 bank、共享 Core、独立 Core 三种布置，逐次验证感测、传输与缓存可见时刻 | tR、并行度、bank 持有至完整搬运结束及 FIFO 替换均明确为场景选择 |
| 页窗口会不会冒充命令信用 | [实际 GPU 地址的首个 20,000 页窗口](../../../experiments/E036_detailed-hbf-p0/pressure/README.md)在每通道 256 条信用下重建 4,096 条在途峰值。分片和 burst 实际同时感测峰值分别为 175 和 1,012。将每通道信用调到 1,024 时，用时比从 5.55 变为 1.69 | 符号扇区可核对地址和完整性。模拟器按拍记录序列化返回，未覆盖任意逐拍握手和链路重试 |
| 能不能把 34k QPS 写进摘要 | [参数分区图](../../../experiments/E036_detailed-hbf-p0/figures/necessary-region.svg)及[全部 324 组条件](../../../experiments/E036_detailed-hbf-p0/analysis/bounds.csv)中，288 组已排除 34k，36 组仍待验证 | 假设每范围一次冷感测。计数结果不是设备通过率，也没有给出可交付的 QPS |
| 模拟器的绝对误差是多少 | [独立审核](../../../experiments/E036_detailed-hbf-p0/verification/review.md)保留原始拒收、修改和通过记录。未取得目标器件计时 | 硬件预测门保持关闭。优先测单 bank 冷读、命中、跨 bank 共用 Core 和深队列饱和，冻结配置后再测试留出轨迹 |

## 只使用离线包

下载 [e036-event-checks.zip](e036-event-checks.zip)，解压后在其中的 `E036` 目录运行。需要 Python 3.11 或更高版本。检查器不安装依赖、不下载数据、不运行模拟器。

```sh
python3 -B -S check.py
```

它检查包内文件指纹，核对第三轮的 25 个正常用例和 19 个预期拒绝，重做跨案例对照与 8 项变异检查，核对单通道 16,384 条命令同时在途的原始日志。随后对 32 个批次和两遍汇总的资源计数独立计算 324 组条件。前两轮记录保留，未当作通过用例。包中已缩短原始命令中的本机可执行文件路径，另存原始校验清单。输入、事件、错误输出和观测值逐字节保留。

## 使用研究工作区

- [构建与原始运行步骤](../../../experiments/E036_detailed-hbf-p0/handoff.md)给出可执行文件的生成方式、输入格式、计时边界和各项公式。只需仓库中的小样本就可以运行详细读测试。用 [E036 的核验程序](../../../experiments/E036_detailed-hbf-p0/verification/recheck.py) 加 `--small` 可单独核对独立用例。
- 完整核验另需本地保存的 E025 页与掩码、E032 GPU 描述符、E036 各运行原始记录及 NumPy。仓库默认忽略 `results/`。离线包不含这些大工件，不能仅凭它从头验证全部 31,143,678 条地址或复算 20,000 页整窗。完整命令见[独立复核](../../../experiments/E036_detailed-hbf-p0/verification/review.md#复现与范围)。
- [打包程序](pack_review.py)接受一个尚不存在的 ZIP 输出路径，基于当前归档生成复核副本。原始运行目录不变。评审包摘要为 `883fed30868da843f41c5795009e5d2a12f8f058ba192478f7eb3c2b973fdab6`。

## 默认构建和历史数据

正式读入口 `hbf_detailed_read`、图搜索页服务、滚动页服务、候选回放和闭环程序都链接同一套 EventLab 时序内核。每个调用方仍需分别注明启用的功能。新的正常读证据不会自动覆盖历史 CUDA、HBM、维护和故障路径。

历史快速时钟迁入 [Example](../../../examples/anns-fast/README.md) 的可选构建。原始脚本、输入、测量、负结果和未完成实验仍可查。旧的页级吞吐、尾延迟与优化排名不能直接沿用。

## 本地集成检查

2026-12-23 在当前工作树使用 GNU C++ 13.3、Python 3.12.3 和 Debug 构建，未启用 CUDA。源文件和二进制以 E036 清单中的指纹为准。尚未运行远端 CI。这些检查与独立审核分开计数。

| 检查 | 结果 |
|---|---|
| 默认目标与依赖 | 目标列表中没有 `refresh_open` 和 `anns_fast_read_example`。核对 `hbf_detailed_read`、`graph_page_server`、`rolling_page_server`、`hbf_page_replay` 和 `anns_loop` 的链接命令，均使用同一 `libhbf_eventlab.a` |
| 默认 CPU 测试 | 143 个注册用例全部通过。141 项合并执行，详细读单独执行。页候选小套件单独指定新输出目录，33 个场景和 14 个反例全部通过，未写入原始证据目录 |
| 索引优化 | 将 FCFS、Device、Page 三项索引同时设为 ON、CHECK 或 OFF，三种构建分别通过详细读测试。[留出 64 个范围](../../../experiments/E036_detailed-hbf-p0/configs/holdout.tsv)在相同模式下的完整输出逐字节一致 |
| 独立示例 | 显式开启 `ANNS_BUILD_EXAMPLES` 后，两个示例目标均可构建，`refresh_open_contract` 通过 |
| 复现 | 在新目录解包并用禁用第三方包的解释器运行通过。重新生成压缩包、条件分区图和首窗配对摘要，三者与原件逐字节一致 |

本机检查日志保存在 `build-p0-int-1223/`，包括 `default-test-1.txt`、`detailed-test-1.txt`、`candidate-1.txt`、`example-test.txt`、`identity.txt` 和 `portable-report.txt`。最初使用系统路径未找到 CMake，随后切换到仓库环境。同步开发期间一次配置遇到新覆盖脚本的替换位置不匹配，另一次链接时命令入口仍在编写。修正并完成实现后重新配置、编译和测试。空错误输出仍保留文件与哈希，证据列表只列非空文件。
