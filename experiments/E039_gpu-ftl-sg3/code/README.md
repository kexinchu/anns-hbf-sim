# E039 复现和接口

先读[预登记](../configs/protocol.md)、[计价假设](../configs/pricing.md)与[无侧表增补](../configs/stable.md)。所有命令从仓库根目录执行。一次测量一个新目录，CPU/GPU 预约和结果存档使用 [record.py](record.py)。全量依赖旧工作树 E036 的目录、排名、行号、原答案和 E038 费用。CUDA 精排还用到本机 38.4 GB 媒体映像和固定查询真值。没有这些数据时仍可以用离线账单重新计算吞吐、响应和判据。

## 检查结果

[离线包](../analysis/result-001/ledgers.zip) 包含 16 个窗口的费用、分组时钟、运行登记和复算脚本。只需 Python 3.11 及以上版本的标准库。下列第二条命令只读取包中的账本。每次使用新的输出目录。

```bash
N=experiments/E039_gpu-ftl-sg3
python3 -B -S "$N/code/report.py" "$N/analysis/offline-repeat-001" "$N/analysis/result-001/ledgers.zip"
cmp "$N/analysis/result-001/summary.csv" "$N/analysis/offline-repeat-001/summary.csv"
python3 -B -S "$N/code/verify_archive.py" "$N/analysis/offline-repeat-check.json"
python3 -B -S "$N/code/closure.py" "$N/analysis/closure-001.zip"
```

[隔离复算](../analysis/offline-check.json) 同时比较两份输出并拒绝篡改过的组账单。要核验每一个 ACK 需要本地原始序列，见[独立复核](../verification/README.md)。压缩包不含原图像和向量，也不代表全部功能测试。

[联调记录](../analysis/closure-001.zip) 保留三次载荷实验的运行清单、组时钟、控制记录、输出键和对应对照。最后一条命令会重算完成吞吐、逐字对比三份答案文件并对照输入和命令指纹。它对照无侧表 ACK 和门铃的登记指纹，没有重新扫描全部 ACK。重新计算命中和距离仍需要原始向量、真值和本地独立复核工具。拥有全部本地原始运行时，加 `--pack` 并指定新文件可重新制作联调记录。

## 按归档计价重跑模拟器

先按照[实验首页](../README.md)构建 build-e039。以下命令从通过指纹核验的归档读取输入。本机缺少原始 commands 或结果目录时，resident、stable、residual 自动从离线账单与已保存的 GPU 范围重建输入，比对实际 CUDA 命令指纹。也可用 [restore_inputs.py](restore_inputs.py) 单独恢复到新目录。不得覆盖原始文件。

```bash
N=experiments/E039_gpu-ftl-sg3
P=.venv/bin/python
"$P" -B "$N/gpu/restore.py" "$N/gpu/device-001"
"$P" -B "$N/gpu/restore.py" "$N/gpu/stable-001"
"$P" -B "$N/code/restore_inputs.py" stable build-e039/stable-restored-001
"$P" -B "$N/code/record.py" repeat-resident-001 cpu "$P" -u -B "$N/code/replay.py" '{raw}' resident
"$P" -B "$N/code/record.py" repeat-residual-001 cpu "$P" -u -B "$N/code/replay.py" '{raw}' residual
"$P" -B "$N/code/record.py" repeat-stable-001 cpu "$P" -u -B "$N/code/replay.py" '{raw}' stable
```

resident 读取 [device-001](../gpu/device-001/summary.json) 和 [price-001](../results/price-001/run.json) 并跑全部 12 遍。residual 只改为保留旧残差及返回费用。stable 读取没有并列秩输入的 [stable-001](../gpu/stable-001/summary.json) 和 [price-stable-001](../results/price-stable-001/run.json)。frozen 用 E038 的原始九列费用表复核时钟，不另收发布。每次都新建冷设备。主项和增补的测量文件以各自运行的原始指纹为准。

单遍入口为 `build-e039/anns_sg3_replay --gpu-sq INPUT_DIR REP TR_US STRICT OUT_DIR`。INPUT_DIR 下放 fees.csv 和 commands0.bin 或 commands1.bin。rep 从 0 起算，TR_US 取 2、3、4，STRICT 为 0 或 1。可选末尾 PREFIX 只验证短轨迹，不能估算吞吐。基准保留原终端格式，未指定 --gpu-sq 时只用于历史页文件。十列费用的最后一列 publish_ticks 是每组发令前的设备端展开与发布费用。账单采用 3 tick/ps，地址到达向上取整为 ps。每组公开时间是批就绪、该槽上次释放、上组发布三者最大值加发布耗时。接收 ACK 顺序保存在 ack.u32，按本遍零基发令序号排列。bells.csv 记录每个门铃的 epoch、起始序号、长度、发布和消费时间。

## 本机 GPU 和真实载荷

先按 [GPU 说明](../gpu/README.md) 进行独立生产者测试。使用仓库原环境。实机记录命令使用新 ID，下面重放既有标准输入。重新测量的结果留在新目录，不自动替换论文费用。

```bash
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
N=experiments/E039_gpu-ftl-sg3
E=experiments/E038_anns-sg3-replay
P=.venv/bin/python
"$P" -B "$N/code/record.py" repeat-score-001 gpu "$P" -u -B "$N/code/score.py" '{raw}' "$N/gpu/device-001"
"$P" -B "$N/code/record.py" repeat-score-stable-001 gpu "$P" -u -B "$N/code/score.py" '{raw}' "$N/gpu/stable-001"
"$P" -B "$N/code/record.py" repeat-price-001 check "$P" -B "$N/code/price.py" '{raw}' device-001
"$P" -B "$N/code/record.py" repeat-price-stable-001 check "$P" -B "$N/code/price.py" '{raw}' stable-001
for rep in 0 1
do
  "$P" -B "$N/code/record.py" "repeat-live-00$rep" gpu "$P" -u -B "$N/code/live.py" '{raw}' "$rep" "$E/results/input-001/raw" "$N/gpu/device-001" --payload
done
"$P" -B "$N/code/record.py" repeat-live-stable-001 gpu "$P" -u -B "$N/code/live.py" '{raw}' 0 "$N/results/price-stable-001/raw/resident" "$N/gpu/stable-001" --payload --stable
```

上面两次原序联调分别对应 live-005 和 live-004，冻结 E038 费用。最后一条对应 live-006，用新费用和设备稳定排序做第一遍联调。`--stable` 只加载 `production.npz`，检测到历史并列秩即拒绝。最后一个目录参数中的 `commands*.bin` 仅在 Graph 结束后用于比对实际消费的命令指纹。若缺少这两个文件，可用前面的 `restore_inputs.py` 分别恢复 resident 和 stable 到独立目录，以恢复目录作为对应的末尾目录参数。stable 的恢复目录也可作为其费用来源。原序联调仍使用 E038 费用。

[计价程序](price.py) 从原 GEMM 和 score-003 的答案回传边界出发。它把三次有效 trial 中位数按组换算，保留准入和回传残差的对照单独生成。[分项精排](score.py) 在计时外从原映像读取真实向量。两个 CUDA 流在不同的 2 GiB 槽上运行，globaltimer 记录写与评分的交集。缩小写入并发后，评分线程块有机会在写入未结束时启动。

[联调程序](live.py) 和 [媒体输入](payload.py) 使用 /dev/shm 中每次新建的有界映射。CPU 负责建图、启动和虚拟设备。GPU 从目录和排名生成完整命令，并从 GPU 产生的组长度初始化槽。虚拟机把原始页写入 20,000 项的返回环，按照模型完成次序发布。GPU 一个 warp 检查序号和代次，完整落位后归还信用。归属由对应批次的排名重建，下一次 plan 不会覆盖评分的位图。只有 GPU 真实评分完成与虚拟评分时间均到达，槽才能复用。每遍只发一次生产与评分 Graph，另有一条接收流，遍末回读答案和诊断。去掉 --payload 可只测控制链。CPU 的媒体访问、页拷贝和轮询耗时不折入目标时间。目标时间采用矩阵的并行 SQ/CQ 分项与模拟时钟。联调单 warp 和仿真桥的主存带宽不能用作目标速率的证据。

## SG3 只读地址对照

`rolling_page_server --sg3-read-only TR_US STRICT` 每行接收通道、通道内 64 B 单位地址、到达 tick。它与通用 HostDriver/DeviceDriver 共用同一协议核。以下两条记录表示同一个读取，首个输入在 1/3 ps 到达，向上取整为 1 ps。

```bash
printf '1 1024 1\n' | build-e039/rolling_page_server --sg3-read-only 2 0
printf '257 0 64 1\n' | build-e039/hbf_detailed_read --profile sk-hynix-3tb --anns-dlu 1 --preloaded 1 --timed 1
```

对全局页 p，通道为 p mod 16，局部页 x 为 p 整除 16。公开 bank 为 x mod 16，块首局部页为 floor(x/4096) × 4096 + x mod 16，公开行号为 floor(x/16) mod 256。物理 plane 为 floor(x/16) mod 8，介质行号为 floor(x/128) mod 256。两个坐标层级分别服务主机条带与内部缓存，不能把 128 个位置当作 128 个可单独管理的公开 bank。本入口限定于维护关闭的只读验证，不改变旧动态 --ftl 配置。

## T148 普通列表与 100 页轮转的配对复算

先读[方案](../configs/list-order.md)。以下命令在项目根目录运行，每次使用新的编号。前两步分别通过 E039 的记录器预约 GPU 和 CPU。普通组由 GPU 生成，保留整页命令，只取消 100 页切分与 200 桶轮转。三种路由的时间均来自经指纹核对的归档。原版 GPU 生产者、详细时钟、价格和原始输入均不修改。重跑会产生新的 CUDA 时间，不应期待每个分项与旧运行逐位相同。

```bash
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
E=experiments/E039_gpu-ftl-sg3
P=.venv/bin/python
"$P" -B "$E/code/record.py" order-gpu-002 gpu "$P" -u -B "$E/code/list_order_gpu.py" '{raw}'
"$P" -B "$E/code/record.py" order-clock-002 cpu "$P" -u -B "$E/code/list_order_replay.py" '{raw}' order-gpu-002
"$P" -B "$E/code/list_order_report.py" order-clock-002 "$E/analysis/order-002"
"$P" -B "$E/code/list_order_context.py" "$E/analysis/order-context-002.json"
```

复核归档时，可只重跑后两条，第三条的运行编号改为 `order-clock-001`，输出位置仍须为新路径。完整核验读取 `/data/anns-hbf-e039-order/<run-id>` 中的命令、逐页 ACK 与门铃。命令哈希见 GPU 的 checks.json，外部输出哈希见各组 receipt.json。应用 QPS 可独立从仓库内各组 stats.json 的 wall_ticks 计算，每秒 3 × 10¹² tick。两遍合并分子为 2,048，分母为两遍总秒数。GEMM 轮转的参照来自 stable-001。历史路由、早期模型对照和实际头排名另依赖 E038 输入合同所指向的 E036_locality-service 工作树。

## T150 · FP32 列表顺序的流水归因

[预先固定的调度约束](../configs/pipeline.md)保留全部 GPU 命令、评分与槽的物理落位，改变可同时活动的组数和在途批数。只在归档时钟副本上改动调度条件。源码、CPU 锁及实际命令见 [pipeline-001](../results/pipeline-001/run.json)。无需 GPU，不更改默认构建或已有输出。大输出和临时文件在 /data/anns-hbf-e039-order 下运行编号独占的目录。先核对本地原始命令和 libhbf_eventlab.a 已存在。复跑须用新编号。

```bash
G=experiments/E039_gpu-ftl-sg3
P=.venv/bin/python
"$P" -B "$G/code/record.py" pipeline-002 cpu "$P" -u -B "$G/code/pipeline.py" '{raw}'
"$P" -B "$G/code/pipeline_report.py" "$G/results/pipeline-002" /home/kexin/.codex/worktrees/2b70/anns-hbf-sim "$G/analysis/pipeline-002"
```

报告最后一项参数必须是新的输出路径。仅复算归档可将第二条命令的输入改回 pipeline-001，仍需保留新的输出路径。[图脚本](pipeline_plot.py)读 pipeline-001 两张分析表。跨工作树只读 E036、E041、E042 的归档，文件摘要保存在 sources.json 中。
