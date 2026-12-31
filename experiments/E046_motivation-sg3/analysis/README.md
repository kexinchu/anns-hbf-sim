# E046 数据来源与复算

以 [main](main/curve.csv) 和[独立检查](../verification/review.md)为准。B4 主图 23 个 SPANN、9 个 IVF、35 个 BANG、9 个停排、8 个 RUMMY。62 个已有查询级或分组档案，13 个用原生 BANG、IVF 和停排流程补采，9 个先取得新路由，再补采真实载荷评分。**最终 84 个设置不使用汇总均值填补计时。** 早期方案中的 67 还计入了 5 个不在图上的固定 96 消融。

## 主表与复现

从本地仓库根目录执行。分析器只读归档，输出到全新目录。无需重新跑 GPU 或 HBF 时钟。

```bash
E=experiments/E046_motivation-sg3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
.venv/bin/python -B "$E/code/analyze.py" "$out/main" clock-001 clock-002 clock-003 clock-004 receiver-001 --route route-001 --actual actual-001 actual-rummy-002
for f in all curve passes targets; do cmp "$out/main/$f.csv" "$E/analysis/main/$f.csv"; done
.venv/bin/python -B "$E/code/plot.py" "$out/main" "$out/figures"
.venv/bin/python -B "$E/verification/audit.py" main
```

- [主曲线](main/curve.csv) 每种参数仅出现一次。segmented_gpu 标出 9 个分段复测点。[完整对照](main/all.csv)里的 B4-split 是 35 头与 RUMMY 320 的另一次验证。优先保留原连续服务的同参数主档，两种协议不混合。B4-fast-rx 仅替换接收端。device-plan 固定原页序，换成设备端列表规划的 GPU 计时。CUPTI 是另一次 BANG 设备活动窗口。[逐遍表](main/passes.csv)保留原始轨迹路径。B64 的 mean_ms 为准入至完成，completion_interval_ms 为完成间隔。
- [SPANN 来源](handoff-spann.md)、[图来源](handoff-bang.md)、[IVF、停排和 RUMMY 来源](handoff-ivf.md)记载各自提取时的状态。SPANN 和 RUMMY 交接中提及的汇总估算仅用于中途检查。最终由 [score_ledger.py](../code/score_ledger.py)核对新输入 SHA-256，替换这些档案的全部应用费和重叠费。保留估算文件名以追溯输入。复算必须带上两组 actual 参数。
- SPANN 的 [actual-001](../results/actual-001/run.json) 使用原始 posting 文件，为同一个 B4 的 6 档 × 2 遍集中准备 74.69 GB 真实载荷。每个设置按各自的新路由独立打分、查验掩码、答案及真值交集，预热 2 次，交错次序种子 123871。RUMMY 的 [actual-rummy-002](../results/actual-rummy-002/run.json) 在 3 GiB 的离线暂存区对每个物理组准备原数据。预读文件合计 59.70 GB。重新执行原 45,865 个组的精排和最终合并，装载与评分次序分离。各组的覆盖地址、每条查询的列表与真值交集全部验证。模拟时仍按原时间顺序计费全部 364,838,907 页，完整查询后续组按当次实际打分时长恢复重叠。暂存不会充当跨查询在线缓存。分段测量改变 GPU 温度、缓存状态和发射间隙，故保留两个协议的重叠参数对照。
- [运行清单](runs.csv) 给出 33 次运行的原始命令、锁、返回值、登记摘要。每个结果目录有 run.json、原始源码和日志。GPU 环境从 code/env.sh 载入。RUMMY 另将 experiments/laion-ivf-rabitq、其下 scale 和 scale256 加入 PYTHONPATH。外部 GPU 命令归档位置在 /data/anns-hbf-e046，摘要见 sq-001 至 sq-005 的 raw/sq.json。复跑硬件需本机索引、载荷、E039 的 EventLab 库和对应环境。新建运行号，依次重新提取、GPU 采集、发令、协议时钟及复算，替换依赖运行号，不覆盖原档。
- [B64 观察器](../code/build.py)只在响应开始时累计并集，对重叠区间只计尚未覆盖的后缀。串行与流水模式都核对了原先的所有状态字段和 ACK、门铃及分组哈希。相同程序的 [B4 时钟](../code/rounds.cpp)每次按依赖边界推进到排空，按每批冷启动保留轮间状态。模拟器使用不可变符号数据，实际向量打分在 GPU 上单独完成。主分析四份 CSV 在新建目录复算后逐字节相同。

## 失败与中间材料

price-001 遇到失效的 CUDA 路径，改用已安装的 CUDA 12 后 price-002 成功。ivfgap-001 预热超时，ivfgap-002 完成。spann-extra-001 原始供数流程超时，后经同批共享离线准备完成实际复测。actual-rummy-001 缺少本地模块路径，补充后第二次通过。actual-001 正常完成，退出码 0，结束标记后出现两条空的 sys.excepthook 报错，根因未确认。256 个批次和全部结果已独立复算通过。未使用不完整运行补点。

first、control、routing、interim2 为中间分析，覆盖不全。control 的双批完成间隔曾写入均值字段，已在主分析中分列。所有最终结果均以 main 为准。[图 PDF](../figures/recall-qps.pdf)和[供数时间 PDF](../figures/spann-time.pdf)由主表直接生成。
