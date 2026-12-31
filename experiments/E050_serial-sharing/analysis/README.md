# E050 复现、数据与核对

## 已归档的重放

根目录为 anns-hbf-sim。使用已有 Python 3.12.3 虚拟环境、NumPy、CuPy、CUDA Runtime 12.9、本机 RTX 4060 Laptop 8 GiB 和驱动 595.99.02。系统默认 NVML 与内核版本不匹配，GPU 运行先加载仓内既有环境。工作区基点为 c58dd196480cca6343c08d92487a59fa3953a584，含已有未提交的实验代码。各次 run.json 记录实际命令、输入、时间、系统和文件摘要，源码快照与原始输出在相应 raw 下。完整命令见 [35 次运行](runs.csv)。

这是对 [E049 查询与原始索引](../../E049_original-serial/README.md)的重新分批和时钟测量。H080 在首次准备时使用过另一工作树已占用的 H078 号，正式协议已更正编号，未改变判据。GPU 锁为 build/laion-ivf/scale/data/30m.gpu.lock，性能测试前检查计算进程。CPU 批量事件模拟使用 /tmp/anns-hbf-e031-cpu.lock，最多 10 个低优先级进程。首个长时钟启动后把仍在执行的进程限制在逻辑 CPU 0–3、8–15，后续执行时预先设置。时钟使用离散事件时间，仿真程序自身的运行秒数不计检索延迟。首轮 RUMMY 额外配对检查受 CPU 竞争影响，受扰记录及另行隔离重测均保留。

## 从封存结果重算

```bash
X=experiments/E050_serial-sharing
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B "$X/code/analyze.py" clock-base-001 clock-ivf-001 clock-rlow-001 clock-bang-001 clock-spann-001 clock-rhigh-001
.venv/bin/python -B "$X/code/supplement.py"
.venv/bin/python -B "$X/code/figures.py"
.venv/bin/python -B "$X/code/report.py"
.venv/bin/python -B "$X/verification/audit.py"
```

前四条 Python 命令只重建派生表、图和主文数值段。独立检查需要保留本地 build/e050 的 GPU 命令缓存和父实验输入。大文件未纳入版本控制。所有结果中 B 指批宽，W 恒为 1。用 grid.csv 的 source 和 run 依次找到单个形状的输入数组及设备结果。精确到查询的延迟由 batches.csv 中每批响应与真实条数得到。paired.csv 的差值统一取 L1 减 L0。BANG 额外的在线规划、强制同步及不计规划三种费用在 bang_sensitivity.csv。当 L1 规划费用为零且没有单列阶段时，请对照各方法的计费文档。

## 重新生成物理请求

先按 [BANG](bang.md)、[列表](lists.md)与[倒排](ivf.md)的记录准备 GPU 计时及轨迹。表中每一行都用 [submit.py](../code/submit.py) 生成整套 GPU FTL 命令，再用 [clock.py](../code/clock.py) 调用 E047 构建的 SG3 后端。旧代号保留，只能用新的输出编号重跑。

| 时钟后缀 | 输入运行 | 覆盖 |
|---|---|---|
| base-001 | list-base-001 | RUMMY L1，L0 首尾宽度 |
| ivf-001 | ivf-trace-001 | IVF 和停排的两级 |
| rlow-001 | list-low-001、list-mid-001 | RUMMY L0 B2–32 |
| bang-001 | bang-online-001 | 图两级 |
| spann-001 | list-spann-001 | SPANN 两级 |
| rhigh-001 | list-high-001、list-wide-001、list-large-001 | RUMMY L0 B64–512 |
| direct-001 | list-direct-001 | 额外不排序 SPANN L0，单列 |

以复跑已归档 BANG 轨迹为例，保证新的输出编号尚未使用。

```bash
source experiments/E047_h200-comparison/code/env.sh
X=experiments/E050_serial-sharing
.venv/bin/python -B "$X/code/record.py" sq-bang-002 gpu .venv/bin/python -B "$X/code/submit.py" '{raw}' bang-online-001
.venv/bin/python -B "$X/code/record.py" clock-bang-002 cpu taskset -c 0-3,8-15 nice -n 12 .venv/bin/python -B "$X/code/clock.py" '{raw}' sq-bang-002 bang-online-001
```

## 计费边界与验证

1. [原始 GPU 命令](../../E046_motivation-sg3/code/queue.cu)用每 256 页一次门铃的格式。分段只为编码及完成验证，每段不超过 524,288 页。验证使用奇偶代次区分目标地址，时钟中每轮结束后才推进，不存在两个交替工作的软件接收缓冲。GPU 生成后压缩保存通道与地址，回解核对逻辑页。两级采用同一份 [SQ/CQ 标定](../../E046_motivation-sg3/results/price-002/raw/prices.json) 和 E047 小网格修正，不重复收取命令费用。
2. 按轮构造 1/3 ps 时间表。每批前后时钟连续，收费不重叠。已有校准的带宽下限取无争用 HBM 4.8 TB/s。HBF 受 20,000 个全局信用、每通道 128 个读 ID、发令间隙、感测、缓冲与回复通道限制。按命令逐一验证实际完成和到达时间，记录链路并集和总和、峰值 QD、sense 与命中。L0 禁止软件合并，但重复物理页请求依旧可能命中硬件缓冲。
3. [22 组交叉检查](../results/parity-001/raw/console.log)用相同命令比较紧凑日历与原始 EventLab 后端。14 组图和倒排使用全部请求，8 组大型列表核对第一完整批。合计 13,296,627 页的逐组结果、ACK 摘要和时间完全相同。主结果均用所有批次。
4. L0 RUMMY B1024 的容量占位头未给 max_pages，分析从封存的分组边界补上 8,192 × 32 字节的队列空间，合计 26,261,168,144 字节，仍超限，原始容量头未覆盖。11 个容量失效点均无虚构时钟。独立复核首轮预检漏导入 Path，修复验证程序后重做，见[核验报告](../verification/review.md)。该问题未改变任何原始实验数据。
