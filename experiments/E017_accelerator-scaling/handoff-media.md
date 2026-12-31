# T040 · 两组请求的精确 HBF 计时缓存

2026-12-16 UTC，media_sweep，H020/H021。负责 [media_cache.py](code/media_cache.py) 和本交接。仓库基线 c58dd196480cca6343c08d92487a59fa3953a584。Python 3.12.3，NumPy 2.4.3，g++ 13.3.0。脚本 SHA-256 为 `262d765677f54dd7c479a2a3165e7138290b7255dff6c656655ca1e4d5ae6b03`，沿用 [E016 media.cpp](../E016_batch-flow/code/media.cpp)，SHA-256 为 `42ef67b8af5e6e05f6cc9aea026ba1aadf9b401543c06eb3ae0201bbaafe3849`。未改动 E016，无 GPU 或网络操作。正式运行、端到端指标、预算筛选、README 和实验元数据由协调者负责。

## 用法

在仓库根执行，RAW 指向协调者新建的本次注册运行的 raw 目录。一次生成 `gpu-001.npz`、`edge-001.npz` 与 `media-cache.json`，遇到同名文件拒绝覆盖。清单最后写入，记录输入和缓存文件的 SHA-256、时钟版本、复核计数以及缺失分组的重放数。异常时保留日志及部分文件，另开新的注册运行目录重试。

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B experiments/E017_accelerator-scaling/code/media_cache.py "$RAW" --workers 2
```

调用端将 E017 的 code 目录放到 Python 搜索路径。两个参数分别为 E016 工作负载原始目录和上一步的 E017 缓存目录。两份 E016 归档分别调用一次 load，复用每个实例以保留内存中的精确重放结果。

```python
from media_cache import load
cache = load("experiments/E016_batch-flow/results/gpu-001/raw", raw_cache_dir)
edge = load("experiments/E016_batch-flow/results/edge-001/raw", raw_cache_dir)
media_start_ms = max(last_media_done_ms, first_ready_ms)
gap_ms = max(0., second_ready_ms - media_start_ms) if split else 0.
media_done_ms = media_start_ms + cache.time(original_trace_row, gap_ms)
```

行号是 `trace.npz` 的 data 原始零基行号。排序或切片时务必保留原始索引。若等齐再提交，首组就绪时间取最后一组发布时间，传 gap 0。返回值是相对真正开始服务时刻的末页落位耗时，**已经包含组间停顿**。批间按 E016 独占 HBF，提前完成的发布可以排队。若需要多个不同批次同时占据 HBF 读单元，须另建联合事件轨迹。路由、SQ、CQ、打分、额外 HBM 竞争、显存和 SLA 由上层处理。

## 硬件假设与推导

固定物理页序、两个分组的去重边界和 4 KiB 页面。16 个 192 GB/s 通道、20,000 个读单元、全局 QD 20,000、20 µs sense、3,000 GB/s 共用接收口。每页落位后归还一个信用。一个 tick 为 1/3000 ns，原生时钟相应的感测、传输、接收分别为 60,000,000、64,000、4,096 tick。参数不随 GPU 加速倍率改变。

- `cache.A/B/C` 为按原始行号排列的毫秒数组。A、B 分别是两组独立从空队列开始的时长，C 是两组同一时刻按原分组顺序提交的时长。无拆分时 A=C、B=0。归档存储整数 tick。
- C 由 E016 对应归档 [flow-001](../E016_batch-flow/results/flow-001) 与 [edge-flow-001](../E016_batch-flow/results/edge-flow-001) 的 W1 时序还原。拆分批对应 delay，未拆分批对应 bulk。按名义批大小、拆分标记、遍次、查询起点还原每行，边界轮使用 nominal 以覆盖尾批。按 SHA-256 识别完全相同的有序页字节，缺的 A/B 才调用原 C++ 重放。正式预计算对输入页文件、轨迹、时序和仿真源码核验摘要。load 重新检查缓存及轨迹，页文件的设备、inode、大小或修改时间变化时再校验其全量摘要。
- 若间隔 g ≥ A，第一组所有资源均已释放，时长严格为 g+B。若第一组页数 N ≥ 20,000，第二组首个请求至少需要 k=N−20,000+1 次落位。第 k 次落位不早于 60,000,000 + 64,000 + 4,096k tick，因此 g 不超过该下界时，按 FIFO 不可能推迟任何页的准入，可以直接返回 C。N 较小时只对 g=0 用此分支。
- 其余重叠情况以原 `media.cpp` 联合重放一次，保持每个组间共享的 bank、通道、QD 和接收口。按整批有序页内容、首组长度和精确 gap tick 记忆结果。仅执行原 C++ 固有的最近 tick 舍入，无插值、额外离散化或两组独立时长叠加近似。预计算还以这些分支重建历史 early 时序的每个不同间隔，逐 tick 比对后写入 warm。后续新间隔仅缓存在实例内存中，不回写归档。`cache.hits` 给出 C、A+B、memo 和 replay 四类调用次数。

## 自检与限制

以下小样本命令退出 0，仅用两条 CPU 工作线程和临时目录，未启动正式实验。两份测试只读选定行的页，不做整份多 GB 页文件哈希。

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -B experiments/E017_accelerator-scaling/code/media_cache.py --self-test --workers 2
```

| 归档 | 抽样批次 | 历史 early 对齐 | 间隔逐 tick 对照数 | C / A+B / memo / replay 调用 |
|---|---:|---:|---:|---:|
| gpu-001 | 4 | 2 | 17 | 14 / 8 / 6 / 6 |
| edge-001 | 6 | 3 | 27 | 24 / 12 / 9 / 9 |

每个间隔查询两次，直接用 E016 的 C++ 时钟作为参照。另核对每组单独服务的 A/B 时长。样本覆盖 B2、B16、B44、末尾不足额批、拆分和未拆分、信用下界两侧、重叠区间、g=A 前后一 tick。共 44 个测试间隔均精确吻合。此处仅为实施者对缓存的单元自检，独立复核和全量结果由相应任务归档。

CPU 加速的主要机会在于减少重放次数。一个只遇到新重叠间隔的扫描仍可能逐批重放全部页面。若后续 replay 计数占主要部分，可以扩展 C++ 接口记录首组实际释放第 k 个信用的时刻，扩大可直接使用 C 的精确范围，或保存分叉点的时钟状态以重放差异后缀。后者要复制 20,000 个读单元及未完成事件，须另行衡量开销并验证。当前不改变原引擎，未声称任何新 CPU 或硬件吞吐加速倍数。

## 协调者正式运行回读

协调者已执行 `bash experiments/E017_accelerator-scaling/code/reserve.sh cache-001 cache`，见 [run.json](results/cache-001/run.json) 与 [清单](results/cache-001/raw/media-cache.json)。退出 0，注册时段 19.997 秒。gpu-001 共 6,080 行，需新算 844 个独立组时钟，回核 2,016 个互异的历史行号和间隔组合。edge-001 共 1,400 行，需新算 659 个独立组时钟，回核 700 个历史组合。2,716 个历史组合全部落在 g ≥ A 分支，逐 tick 吻合。这说明在 E016 原始执行速度下，第二组发出时第一组已读完。GPU 加速后仍须逐批判断 g 与 A 的关系。历史归档本身未覆盖重叠分支的正确性，重叠分支以小样本直接对照为证。
