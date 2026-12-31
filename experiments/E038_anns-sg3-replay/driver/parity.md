# T135　整页调度的逐请求差分

2026-12-24 UTC。[事先登记](parity-plan.md)限定比较对象为冷启动、无故障、静态只读、每次 4 KiB 的成功整页 burst。参照端独立运行 [HostDriver 与 DeviceDriver 的正常读入口](README.md)。应用端使用 [StaticBurstStream](../../../src/anns_sg3_replay.cpp)，合并同页的逐拍回调，按请求年龄选择就绪项。两端共享 EventLab 的介质、缓存和链路资源实现，这项检验能发现调度差异，不能单独验证底层器件参数。

**14 个场景全部通过。** [本轮档案](parity-001/run.json)共 31,812 个请求，其中真实前缀在不同设定下重复播放 28,672 次页读，另有 3,140 次合成页读。318,120 个时间字段和 31,812 个 AXI ID 均无差异。31,531 次感测、281 次缓存命中、各项排队统计与最终接收时刻一致。普通路径共核对 2,035,968 拍。[逐场景结果](summary-001.csv)和 [170 份原始文件的校验清单](parity-001/SHA256SUMS)可离线复核。

应用二进制 SHA-256 为 `b15ced491ad3978a55415cafebffe4121d92b8276593ddd0d396bb030d3bfafc`，与[整遍运行](../results/matrix-001/run.json)相同。参照端为[先前通过预编程对照及旧版回归的构建](receipt-001.json)。[审查者独立样本](../verification/parity-001.json)与本轮使用相同的两个构建，另行计数。早先为检验解析器运行的 [3 个普通端样本](ref-probe-001)以零时刻开始，没有计入本轮。

## 证据与判据

[逐页差分程序](parity.py)首先复查 [input-001](../input/input-001.json) 中两遍 SQ 和费用表的哈希。第一遍使用原始前 4,096 个页请求，交叉 2、3、4 µs 的感测时间与独立 plane、同 bank 互斥两种仲裁。第二遍取同样长度，检验 2 µs 的独立 plane。另设 7 个合成样本，页序列与费用表均随场景保存。所有样本冷启动，允许读取期间自然命中。

1. 按发布序号 `id` 对齐两端的逻辑页。先从首批费用和单发令口节奏独立校验每个 `offer`。第 i 项从零计数，在 `ceil((front_ticks + 3000 × i) / 3)` ps 向设备可见。以该时刻送入参照端 `--timed 1`，保留主机排队造成的 `handoff` 延迟。
2. 逐项比较 10 个整数 ps 字段 `offer handoff accepted sense media finish decode egress response done` 及每通道分配的 AXI ID。命中缓存而未感测时，`sense media finish` 均置零。检查通道、置换后物理地址、每命令 64 拍、每拍的数据令牌和累计向上取整的到达时刻。同一 ID 在释放前不得复用。
3. 核对两端的感测、缓存命中、Core 占用与等待、链路占用、端口在途数、接收和出口队列峰值及最终排空状态。详细事件中的 `peak_sensing` 仅统计感测时段，应用的 `peak_arb` 还包含 Core 传输与传播占用，两值分开保留。
4. 用参照端逐页 `done` 排序，按 `tail = max(tail, 3 × done) + 4096` 重建 3 TB/s 的 HBM 接收确认时钟。每 tick 为 1/3 ps。同一 tick 按硬件完成、归还接收信用、外部发令的次序复算峰值和最终时刻。[离线复核](audit_parity.py)同时检查各级累计等待、单槽释放和覆盖范围。

## 第一遍的六种条件

下表均为首个 `offer` 到最后一页 `done` 的间隔，单位 µs，不含首批前端费用及末次 HBM 接收确认。最右两列为单页最大主机排队时间 `handoff − offer`，单位相同。每个场景都有 2,048 条命令在主机等待。不同参数改变了压力和时序，两端在六种条件下给出了相同的每页结果。

| 感测 µs | 独立 plane | 同 bank 互斥 | 最大等待，独立 | 最大等待，互斥 |
|---:|---:|---:|---:|---:|
| 2 | 11.047138 | 47.078397 | 1.255761 | 14.453733 |
| 3 | 16.047138 | 70.078397 | 3.255761 | 23.453733 |
| 4 | 21.047138 | 93.078397 | 5.255761 | 32.453733 |

两遍 [SQ](../input/contract.json) 的首 4,096 个页号及顺序完全相同，最早差异在从零计的第 76,798 项。第二遍前缀检验不同的计时原点及取整。两遍首批费用依次为 1,241,200,988 和 1,145,975,652 ticks，在设备侧分别于 413,733,663 和 381,991,884 ps 开始。

## 压力样本

| 场景 | 请求数 | 实际覆盖 |
|---|---:|---|
| `port` | 384 | 单通道同时用满 128 个 ID，入口峰值 16，出口峰值 8 |
| `bank-g0`、`bank-g1` | 各 96 | 同一逻辑 bank 上的八个 plane，感测峰值从独立时的 8 降至互斥时的 1 |
| `cache` | 12 | 同一位置四页交错重访，感测 4 次、命中 8 次 |
| `tie` | 2,036 | 同刻释放、等待者发起、新命令接收，还包含一次缓存命中 |
| `mixed` | 512 | 交错热点与单通道拥塞，感测 241 次、命中 271 次 |
| `last` | 4 | 访问最高合法页 134,217,727 和第 0 页，重访命中一次 |

[同刻样本](parity-001/raw/tie/reference.csv)中，第 1 个请求完成感测和 Core 返回、第 2 个请求开始感测、第 2,035 个请求获设备接收，均发生在 415,790,726 ps。第 2,035 个请求等待到 417,824,726 ps 才开始感测。第 2,036 个请求重访页 0，直接走缓存命中路径。[应用端时间线](parity-001/raw/tie/candidate/trace.csv)中的仲裁顺序和时刻一致。

## 复核与重跑

从仓库根目录使用 Python 3.11 以上版本，保留断言。离线核查不启动仿真。每个场景的 `normal.stdout.gz` 为普通详细读事件，`reference.csv` 为提取后的请求时间线，`candidate/trace.csv` 按返回顺序存储应用记录。直接按文件行号对照会把乱序完成误作差异。校验清单覆盖两端的原始输出和两份采集时源码。

```bash
p=experiments/E038_anns-sg3-replay/driver
(cd "$p/parity-001" && sha256sum --quiet --check SHA256SUMS)
python3 -B "$p/audit_parity.py" "$p/parity-001" | diff - "$p/summary-001.csv"
```

重跑要求已有 [输入](../results/input-001/run.json)，使用独立构建目录中的两个可执行文件，并选择未使用的轮次名。脚本按场景取得项目 CPU 排他锁，各子进程单线程，时限 180 s，无 GPU。程序拒绝覆盖既有记录。若只复查某一个场景，可在轮次名后追加场景名，如 `tie`。

```bash
export PATH="$PWD/.venv/bin:$PATH"
p=experiments/E038_anns-sg3-replay/driver
for target in hbf_detailed_read anns_sg3_replay
do
    d=build-e038
    if [ "$target" = hbf_detailed_read ]; then d=build-e038-driver; fi
    cmake -S . -B "$d" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DANNS_BUILD_EXAMPLES=OFF -DANNS_CUDA_VALIDATION=OFF
    cmake --build "$d" --target "$target" --parallel 2
done
run="parity-check-$(date -u +%Y%m%dT%H%M%S)"
python3 -B "$p/parity.py" "$run"
python3 -B "$p/audit_parity.py" "$p/$run"
```

## 适用边界

原始 SQ 前缀只使用一次首批前端费用，单槽，按 1 ns 间隔连续发令。它覆盖端口反压和内部同刻仲裁，未覆盖同刻多条外部发令、20,000 个全局在途请求满载或 AXI 编号回绕。每拍数据和时钟由参照端逐条检查。应用端合并页内回调，只检查区间首尾令牌与完整页的完成时间。符号令牌不包含向量内容。没有在此处检验写入、重试、故障或 GPU 精排。整遍吞吐、双槽重叠、目标 GPU 假设和质量仍须查看[应用实验](../README.md)。后续若扩展聚合范围或改变发令顺序，需同步增加逐请求样本。
