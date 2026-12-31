# T165 · B4/W1 的 IVF、FusionANNS 和 RUMMY 数据来源

> 后续已对缺失档执行完整 GPU 评分。此交接保留中间的条件估算记录，[最终分析](README.md)和[独立复核](../verification/review.md)均采用真实载荷的分段计时。

E046 对应的截图来自 Git 快照 `855c7278813cad1db339f9152c86c15ef8f03d51` 中的 `experiments/E028_recall-qps-30m/analysis/primary-points.csv`。主检出历史目录含 5 个 IVF 深度、5 个 FusionANNS 深度、4 个 RUMMY 深度。快照仅保留补点的汇总，未保留该工作树忽略的逐批 NPZ。因此必须区分原始归档、GPU 复测和仅能从总时间重建的点。脚本只读取仓库内的原始文件，所有运行均在 E046 独立 ID 下保存。本记录由 T165 执行人完成，尚需独立审核。

## 共同约束

LAION 30M，512 维 FP16 库，B4、W1、7 GiB 显存。1,024 条 FP32 查询及精确 Top-10 的 SHA-256 前缀为 `cbd05e552a87abbc` 和 `e5892f7430bd2fae`。脚本核对完整摘要。两遍反复使用同一组查询。

每个逻辑请求由上层算法决定列表、候选和槽位。已有算法的主机成本仍在计时中，包括 IVF 的 NumPy 去重与逻辑页分组、FusionANNS 的分轮反馈和 RUMMY 的按列表打包。没有把 CPU 作为 FTL 或完成通知设备。所有旧模拟器等待及提供本地页数据的夹具传输均剔除，页表到新 SG3 命令、完成确认与回收由 E046 的 GPU 队列和新时钟另计。该协议不能证明三个应用的全部控制代码已经搬到 GPU 上。

## 可直接回放的归档

[trace_ivf.py](../code/trace_ivf.py) 从 [ivf-001](../results/ivf-001/run.json) 输出 24 条 trace。原图控制文件为 [recall-qps.csv](../../laion-ivf-rabitq/tier-frontier/figure/recall-qps.csv)，原始输入位于仓库的 `build/tier-frontier/{ivf,rummy}`。每条 trace 记录来源摘要。

* IVF 与 Fusion 共用 160、180、320、350、480 五档预探测和实际 Top-256 候选。固定 256 对应一次冷长码、一次向量，停止策略对应一次冷长码和三次 32 条向量。全查询均在第 96 个候选后满足提前停止条件。独立复算真值交集、两方法的候选字节和冷长码哈希、各批原始页顺序、页数、软件时长。两遍之间个别批次在并列边界上的页号不同，逐遍保留。长码记录级字节数缺少短名单，只提供 `useful_raw_bytes` 单列，不把它当作完整记录带宽。
* RUMMY 对 80、160、320、480 四档保留了真实返回、GPU 每组计时、旧组时序及各批页数，缺少路由 ID。先用相同质心和旋转重建，5 个批次有 FP32 截止边界差异。仅接受差距不超过 1e-6 且唯一吻合存档列表数、共享及未共享页数的交换。全部 32,942 个 8,192 页以内的组逐一复现了原计时签名。再用 [rummyroute-001](../results/rummyroute-001/run.json) 在 4060 上跑原 CuPy 路由，4 档共 1,024 批的选中列表集合、每批读页和真值交集全部相符。
* RUMMY 双缓冲严格等价于首组读取、其后各组读取与前一组 GPU 打分取较大者，末组打分另计。每批前后控制另加。对四档每批重算均与存档服务时间相差小于 1e-6 µs。物理页字节按 4,096 B 计，参与打分的唯一向量字节按实际列表长度乘 1,024 B 计，排除尾部填充。

## RUMMY 补充点的条件重建

[route_rummy.py](../code/route_rummy.py) 在单 GPU 锁下重新运行八档真实 B4 路由。八档路由选择的真值成员数与历史截图库返回召回均一致。没有重跑缺档的逐向量 GPU 打分。完整扫过四个缺档需另从本地文件提供约 1.16 TB 载荷。实机原料预热有超时记录，未把 `collect_rummy.py` 的备用全量采集路径用于证据。其导出路径同样未运行。

[estimate_rummy.py](../code/estimate_rummy.py) 从上述 GPU 路由重建选中列表、准确分组和旧时钟。以 [rummy-est-001](../results/rummy-est-001/run.json) 中的 [原始汇总副本](../results/rummy-est-001/raw/run-points.csv) 为准。新增 p200/260/300/365 四个点和 p320 的另一份历史确认档。p300 仅有两遍合并值，导出一条合并 trace，其 `archive_repeats` 为 2。所有这些补点带 `estimated=1`，不应报告它们的 P99 或跨遍方差。

令每批第一组暴露，后续每组均被前一组打分覆盖。该条件下新平均批时长等于归档平均批时长减去复现的旧首组等待，再加新首组 FTL 和 SG3 服务时间。四档完整原始记录中，共 31,918 个非首组的前驱 GPU 打分最短为 175.371 µs，旧组读最长 120.128 µs。在 [clock-001](../results/clock-001/run.json) 和 [price-002](../results/price-002/run.json) 下，这四档新队列加读取最长 138.852 µs，非首组最小实测重叠裕量 36.602 µs。补充档用 175.371 µs 作为重叠条件检验。将其余归档总时间均分到 256 批只是输入格式所需，不能把均分的批时长当成观测值。任一非首组开销超过该下界就应单独检查，不可无条件接受。

| nprobe | GT 命中数 / 10,240 | 新轨迹组数 | 整页请求数 | 重建的旧首组等待 µs/批 |
|---:|---:|---:|---:|---:|
| 200 | 9,461 | 6,449 | 51,040,438 | 55.440 |
| 260 | 9,641 | 8,297 | 65,895,602 | 53.274 |
| 300 | 9,745 | 9,515 | 75,732,246 | 53.557 |
| 320 | 9,784 | 10,127 | 80,628,666 | 52.780 |
| 365 | 9,849 | 11,477 | 91,541,955 | 51.749 |

原档 320 的单遍在 clock-001 达到 95.546875% 召回，435.733 QPS，9.17993 ms。它可独立于补充点作对照。截图 320 还包括另一遍较慢的采集，前表中的第 4 行对应后者。不能用单遍数字代表截图的两遍合并结果。

## IVF 与 FusionANNS 补测

[ivfgap-001](../results/ivfgap-001/run.json) 在原数据预热中达到 130 s 超时，未产生样本。原查询、原顺序和前端不变，以更长的 245 s 时限重新预约同一 GPU，[ivfgap-002](../results/ivfgap-002/run.json) 正常结束。五档在单 GPU 锁内预热真实页，重新执行 512 个 B4 的原生检索和精排。峰值 6.427 GiB。分别经过 [export_ivf.py](../code/export_ivf.py) 的候选、页号、答案与计时检查，导出 [ivf-extra-001](../results/ivf-extra-001/run.json) 的 20 条 trace。固定 Top-96 消融只作归档，不进图。连同路由和失败时间，T165 三次 GPU 锁总计 219.4 s。无新增硬件假设。

| nprobe | 复测 Recall@10 | 固定 256 应用时间 ms/批 | 停止策略应用时间 ms/批 |
|---:|---:|---:|---:|
| 220 | 92.4072% | 3.3645 | 3.9291 |
| 275 | 93.8184% | 3.5816 | 4.1515 |
| 350 | 95.2979% | 3.8266 | 4.3848 |
| 420 | 96.1328% | 4.1036 | 4.6743 |
| 600 | 97.3242% | 4.9003 | 5.4694 |

以上只列应用费用，不含 GPU FTL 和 HBF。p350 与原先两遍的应用费用分别相差约 0.76% 和 1.02%，保留两遍新测与两遍原档共同聚合。420 与 600 的新测召回相比截图分别变化 −0.0049 和 +0.0098 个百分点。其他补档召回与截图的原来补档一致。曲线使用实际新测值。

## 复现与待核对

从仓库根目录执行。记录器自动预约对应资源，并为每个运行保留代码快照、输入摘要、控制台和返回码。运行标识以下均用新值，以免与上述归档碰撞。用环境中可用的 CUDA 12 运行时替换历史环境脚本里不存在的旧目录。

```bash
E=experiments/E046_motivation-sg3
B=experiments/laion-ivf-rabitq/tier-frontier
source "$B/../scale256/strongdram/env.sh"
export CUDA_PATH=/home/kexin/.cache/uv/archive-v0/tKAOHUScqvmXuErX/nvidia/cuda_runtime
export LD_LIBRARY_PATH="$CUDA_PATH/lib:$LD_LIBRARY_PATH"
.venv/bin/python -B "$E/code/record.py" ivf-repro check .venv/bin/python -B "$E/code/trace_ivf.py" '{raw}/traces'
.venv/bin/python -B "$E/code/record.py" ivfgap-repro gpu timeout 245 .venv/bin/python -Bu "$B/ivf_frontier.py" --size 30 --n 1024 --probes 220 275 420 600 350 --widths 256 32 -96 --repeat 2 --prewarm --output '{raw}/ivf'
.venv/bin/python -B "$E/code/record.py" ivf-extra-repro check .venv/bin/python -Bu "$E/code/export_ivf.py" '{raw}' ivf ivfgap-repro
.venv/bin/python -B "$E/code/record.py" rummyroute-repro gpu timeout 30s .venv/bin/python -Bu "$E/code/route_rummy.py" '{raw}'
.venv/bin/python -B "$E/code/record.py" rummy-est-repro check .venv/bin/python -Bu "$E/code/estimate_rummy.py" '{raw}' rummyroute-repro
```

最后一条命令另与原 `ivf-001` 的 4 个归档列表对照。需要保留该原始运行。独立确认的重点是每个补充 RUMMY 档的新 SG3 等待与发令、完成费用是否均被前驱组覆盖，并排除这些条件重建轨迹的 P99。若需要精确的每批 RUMMY 尾延迟，后续需要单独重采完整 GPU 打分。

T165 改动限于本实验的上述四份已执行代码、备选 `collect_rummy.py`、本交接记录、两次 GPU 采集、一次失败及两次验证导出。已核验归档与新测的逻辑顺序、重复归属、回传页数、真值、容量和计时分解。未改项目登记、模拟器或上游算法。

## 完成后的重叠条件复核

[check_rummy.py](../code/check_rummy.py) 直接读取两次时钟的原始分片、GPU 队列价格和旧组计时，不导入报告汇总程序。[rummy-check-001](../results/rummy-check-001/raw/rummy.json) 在补充轨迹的 44,585 个非首组上未发现推翻重叠假设的个例。最大读与 FTL 合计 138.852 µs，比所假定的前驱 GPU 下限少 36.519 µs。9 条轨迹的合计时长用首组公式和双缓冲公式复算的最大差小于 5e-10 µs。该代数核验仍依赖补档 GPU 时长下限，不能替代缺失的原始分组打分计时。

补档 p300 估计 429.37 QPS，p320 的另一遍估计 404.44 QPS。若将后者和原 p320 按时间合并，得到 419.50 QPS，95% 门槛将取 p300。仅接受完整逐组档案时取 p320 的 435.73 QPS。两种口径均明显低于对应 IVF 和 SPANN。主表保留完整归档，额外估计单列。

```bash
.venv/bin/python -B "$E/code/record.py" rummy-check-repro check .venv/bin/python -Bu "$E/code/check_rummy.py" '{raw}' clock-001 clock-003
```
