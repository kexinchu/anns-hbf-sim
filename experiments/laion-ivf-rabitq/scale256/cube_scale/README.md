# LAION 严格 Top-256 在 16 通道 HBF 上的端到端对照

单张 RTX 4060 Laptop GPU，显存预算 7 GiB，使用同一组 1,024 条评测查询。每档都重新执行原 IVF–RaBitQ 检索，随后交付本档冻结的 256 个候选，读取其全部精确向量，计算距离并返回 Top-10。固定读取与按页反馈在同批内读取相同的唯一页集合。反馈先查询靠前候选，用当前精确第十名的距离安排下一波，最后读完其余候选。全显存、主存和实盘 NVMe 对照沿用前轮记录。[非 HBF 原始对照](../figure/strong_scale.csv)

| 库规模 | 逐条核对的有序 Top-10 | Recall@10 | IVF 探查分区数 | 本轮阶段采样显存峰值 |
|---|---:|---:|---:|---:|
| 1M | 1,024/1,024 | 95.879% | 20 | 1.335 GiB |
| 10M | 1,024/1,024 | 96.924% | 200 | 5.273 GiB |
| 30M | 1,024/1,024 | 96.563% | 480 | 6.427 GiB |

1M 和 10M 的码都驻留显存。30M 在显存中保留所有短码和 650 万条精化记录。先用短码得到 512 个 ID，再取溢出的长码并选择固定的 Top-256，最后取完整向量。用真实 GPU 和软件的取页边界计时。测试夹具从本机主存取数据、拷贝到 GPU 的耗时由同一批页地址在 HBF 模型上的完成时间替代。结果属于本机软件加模拟 HBF 的端到端性能。

## 模型与负载

每通道有 1,250 个独立等效冷页读单元、192 GB/s 有效返回链路，总共 16 个通道，单向 3,072 GB/s；每页 4,096 B，sense 20 µs。页号在各读单元和通道上交织，响应最后一个字节返回后释放全局队列额度，最多 20,000 页在途。sense 与返回链路可流水，按只读、无刷新、无缓冲区额外阻塞建模。均衡连续地址校准能持续达到 3,072 GB/s。30M、batch 4 的 512 段真实地址在独立 Python 模型及 C++ 模型中逐时钟刻度一致。[校准程序](check_cube.py)

串行一次处理一个微批。自然流水允许其他微批在本批等页时使用 GPU，按最老可运行请求优先调度，一个 GPU/主机软件执行器在段边界切换。主动配对在另一批正在计算相反类型的地址时最多等 2 ms，再共享同一 HBF 控制器发页。1M/10M 没有长码页需要取，两种流水的执行顺序完全相同。三者均须在计算真正揭示地址后才能发页。此组 GPU 调度不会抢占已经运行的计算段。

1M/10M 扫 batch 1、2、4、8、16、32、64、128，30M 扫 1、2、4、8、16、32。串行有一个槽，流水有 2、4、8、16 个微批槽，每个槽保留自己的查询状态，允许在途查询数等于槽数乘 batch。按实测显存峰值、已预留暂存区、每槽最大页波和元数据核算 7 GiB。不能分配的点也记录。相同 b 和策略下增大容量而无额外收益时取较少的槽。

负载是开放泊松到达，逐查询延迟包含凑批、排队、GPU 检索、介质与精排。先短扫，再以两条独立的 8 秒轨迹验证，均丢弃开头 20%。两条轨迹在保留窗口与其后半段分别满足均值 ≤10 ms，且完成速率达到实际到达率的 97.5%，才标作达标。表中最高点限于实测离散网格。P99 单独列出。用相同种子比较同一到达率下的不同策略。

## 指标

- `tier_GBps` 为整个观测窗口内实际返回的物理页字节除以耗时，含长码和原始页，GB 为十进制。`active_GBps` 的分母仅计介质存在在途页的时间。查询的有效精排载荷为每次 256 × 512 × 2 B。
- `ready_issue_mean/p95/max` 衡量一次地址揭示事件可发的页数，包含之前已知而等待发出的页。`known_time_mean` 为任意时刻平均已揭示未返回的页数，`outstanding_mean/max` 为已真正进入控制器且未返回的页数。三者使用的分母和计数范围不同。
- `gpu_busy` 含 CPU 上的页地址组织、软件调度与 GPU 工作。`kernel_summary.csv` 另计 CUDA kernel 时间并集，包括独立的精排 kernel 时间。判断 SM 活跃率需要硬件计数器。
- `zero_limit.csv` 保留逐行的实测 GPU/软件计算、凑批、到达和排队，将全部介质波耗时置零。每个 batch 独立扫到达率，每个有合格点的最高负载均与 C++ 控制器的双种子结果核对。此上限限定在当前索引、检索实现和单执行器。

## 复现

从仓库根目录加载 `experiments/laion-ivf-rabitq/scale256/strongdram/env.sh`。固定候选、真值、GPU 库及数据路径沿用严格 Top-256 基线。[原始负载及数据说明](../figure/strong_method.md)

```bash
source experiments/laion-ivf-rabitq/scale256/strongdram/env.sh
work=experiments/laion-ivf-rabitq/scale256/cube_scale
for size_m in 1 10 30; do
  flock build/laion-ivf/scale/data/30m.gpu.lock taskset -c 4-7 .venv/bin/python "$work/stages.py" "$size_m"
done
.venv/bin/python "$work/check_stages.py"
.venv/bin/python "$work/check_cube.py"
.venv/bin/python "$work/sweep.py"
.venv/bin/python "$work/zero_limit.py"
.venv/bin/python "$work/opportunity.py"
export PYTHONPATH="$PWD/build/qd30/py:$PYTHONPATH"
flock build/laion-ivf/scale/data/30m.gpu.lock taskset -c 4-7 .venv/bin/python "$work/confirm_live.py" 30 --policies serial natural paired
for size_m in 1 10; do
  flock build/laion-ivf/scale/data/30m.gpu.lock taskset -c 4-7 .venv/bin/python "$work/confirm_live.py" "$size_m" --policies natural serial
done
flock build/laion-ivf/scale/data/30m.gpu.lock taskset -c 4-7 .venv/bin/python "$work/matched_live.py"
.venv/bin/python "$work/live_results.py"
PYTHONPATH="$PWD/build/laion-ivf/strict256/plot-packages:$PYTHONPATH" .venv/bin/python "$work/report.py"
```

阶段采样、控制器校准、网格扫点、在线复核和 Nsight 报告分别位于 `build/cube_scale` 下的 `stages`、`controller_validation.json`、`all_trials.csv`、`live` 和 `profile`。阶段文件保留逐批 GPU 时间及全部 4 KiB 页号。在线复核在虚拟服务时钟中每次真正执行 GPU 请求，检查所有波的地址和最终有序 Top-10，重新测量每个段的耗时。持续检测同时使用 GPU 的进程，有干扰的窗口单独重跑。GPU 空闲间隔按模拟时钟推进。

## 归因

同一到达负载下，另给自然流水一个理想信息条件。每个微批一入场就揭示该批全部真实地址，仍返回相同的页、执行相同总量的 GPU/软件工作，二者都结束后才允许完成。此条件包含对在线反馈结果的完美预知，用于估计候选依赖可挽回多少性能。30M 固定组在 765 到达 QPS 下均值从 9.55 降到 7.96 ms。30M 按页反馈在 590 到达 QPS 下从 9.63 降至 8.22 ms。两组均已隐藏全部模拟取页时间。孤立批的平均介质时间分别从 103.24 和 143.08 µs 降到 63.63 µs，端到端差值还包含在途微批竞争执行器时的排队放大。[反事实实验入口](opportunity.py)

固定读取的独立 Nsight 采样为 1M/b32、10M/b16、30M/b4，各取 12 个微批。测得 kernel 活跃时间并集为 0.721、2.171、3.211 ms/批，对应非介质 GPU/软件路径为 2.393、3.466、4.356 ms/批。30M 的短码内积和质心打分分别为 1.688 和 1.017 ms/批，精确距离 kernel 为 0.0037 ms/批。1M 的非介质路径花在 CUDA kernel 之外的时间占比更高。状态切换及地址整理已计入相应的软件服务阶段。[Nsight 统计入口](profile.py)

30M 固定读取在同一 720 到达 QPS 下完成约 720 QPS。串行、自然流水、主动配对的在线平均分别为 7.89、9.11、9.32 ms。配对将一次地址揭示时可发的页均值从 1,313 增至 1,401。已知未返回页的时间均值从 10.2 增至 188.9，其中实际在途的时间均值从 10.2 变为 10.3。介质活跃时返回带宽从 104.4 升至 108.9 GB/s，但整个窗口内两者均为 1.94 GB/s。每查询产生约 2.69 MB 物理读流量，在此布局和批量下，要持续消耗 3,072 GB/s 约需 114 万查询/秒。

[逐负载在线结果，含失败点](../figure/cube_live.md) · [在线复核图](../figure/cube_live.png) · [阶段回放全扫图](../figure/cube_scale.png) · [全部批量和并发组合](../figure/cube_scale_configurations.csv)
