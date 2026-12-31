# Base Die 回放与计量

`code/address.hpp` 将通道内 64 B 地址分解为 4 KiB DLU 和页内偏移。DLU 低四位选 bank，接下来两位选 die，其余位依次给出块内页与块。GPU 每条命令的 x 字为通道内 64 B 地址，z 字低四位给出通道，高位给出要回传的 1 KiB 向量个数。每个 die 采用 16 个 bank，每通道采用 4 个 die，对应 OCP v0.7.0 §4.6 的示例组织。§5.4.1 将 NAND 块大小交给产品，本实验设每个 bank 块含 256 个 4 KiB 页。固定地址、无重映射的只读模型使用块/块内页选择正确性夹具中的数据。感测争用的单位为 `(channel,die,bank)`，不同块仍可能在同一 bank 排队。

`code/replay.py` 读取正确性运行实际导出的 GPU `(x,z)` 命令流，逐页对照冻结的 LAION 轨迹与掩码，再将命令流传给 `code/bank_clock.cpp`。两次计时独立驱动整个端到端时钟。每次先按批对七个 trial 的整批生产图时长取中位数，以同一份 E031 确认轮的整批中位数为基准，将两者差额乘以原有 H200 费率 14.56128/67 后加回 E030 的整批前端。分段开销按同轮同批同 trial 的差额取中位数，再按 E031 的 graph-end 映射每个前缀。从 GPU 发布即可进入 SQ。平行对照保留 20 µs 感测、16 条通道、回传成本、QD 20,000、两块评分缓冲和原 GPU 精排时钟，允许同一 bank 同时开始多个感测。FIFO 受限组每个 bank 同时只感测一个页。

两遍各自重置控制器和准入时钟。`gates.csv` 包含每个分段对应的发布、首笔提交和末笔提交；`batches.csv` 包含从同一个批前端起点分别到首次发布、首次 SQ 接收、最早实际 NAND 感测和最早数据接收确认的时间（µs），并保留绝对 tick。首次感测对该批全部请求取最小值。`passes.csv` 按遍与合并两遍报告 QPS、P99、所有页上平均的 bank 等待、首次事件、回传及精排争用。P99 使用重复到每个查询的批延迟。`timeline.npz` 保存完整评分事件与控制器计数，`_banks` 每批四列对应最早感测 tick、累计等待 tick、排队页数、首次数据确认 tick。一个 µs 等于 3,000,000 个 tick。

`contrasts.csv` 中所有“收益”为正时表示分段改进，用两方案总墙钟差除以 32 批给出端到端周期收益（µs/批），P99 独立比较。`gain_removed_by_fifo` 取关闭 bank 串行时的分段收益减去开启时的收益，负值说明该指标的分段收益在串行模型中增加。页级平均排队时间描述并行请求的驻留，不等于端到端周期惩罚。

```bash
E=experiments/E032_ocp-bank-submit
P=.venv/bin/python
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B "$E/code/record.py" bank-unit-repro cpu "$P" -B "$E/code/bank_test.py"
"$P" -B "$E/code/record.py" replay-repro cpu "$P" -B "$E/code/replay.py" \
  --commands "$E/results/scores-bounded-001/raw/commands.bin" --gpu-raw "$E/results/gpu-shared-confirm-001/raw" --out '{raw}'
```

`bank-unit-001` 验证跨块同 bank 排队，相同 bank 序号在不同 die 或通道并行，同时验证精确首笔提交、感测、回传时钟和计费。E031 原有入口保留，`legacy-clock-001` 对两遍全量轨迹复现旧整批时钟。进一步改变配置前应先从目标 HBF 产品标定单 bank 感测并行度和读延迟。

使用 `--frozen-e031-timing` 可单独检验在 E031 GPU 发布时间保持固定时的 bank 归因，`--gpu-raw` 必须指向 E031 的 GPU 计时归档。该方式允许已完成的 `host_scores.py` 主机正确性回放输出的同形状命令流。原始 CSV 和 manifest 同时记录命令生成方与计时来源；此条件回放不包含新 GPU 编码费用。主实验默认要求新 E032 GPU 计时和 GPU 命令两者都已归档。
