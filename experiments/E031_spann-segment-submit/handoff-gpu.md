# T101 · SPANN 分段发页的 GPU 实现与计时

## 设备接口

[`code/segmented.py`](code/segmented.py) 在当前 CUDA 流中提交，支持 CUDA Graph。索引和原始 posting 映射沿用 E030。每个批对全部静态列表执行一次标记、计数和扫描，按 GPU 计算的有序物理页前缀定位各段涉及的 bitmap 块。每段使用 `[ordinal*grain, min((ordinal+1)*grain,n))` 的 SQ 槽号；位于块中间的边界会在 emit 内裁剪。所有有效页均保留 E025 页序、四行掩码、全局槽号与 E021 范围描述符，最终 E021 bell 仍给出整批完成。构图和运行时均无需将实际页数回传给 CPU 决定下一次发核。

```python
planner = SegmentedSubmit(index, capacity, grain)
with stream:
    stream.begin_capture()
    planner.enqueue(meta, pages, slot, masks, sq, bell, epoch)
    graph = stream.end_capture()
```

每个 in-flight 生产者独占 scratch、页到槽映射、输出 SQ 与范围账本，待消费者排空后以新的正 epoch 复用。分段账本在 `planner.ranges[s]` 中保存四个 int32，依次为就绪 epoch、独占尾槽、整批页数以及保留位。每段描述符写入完成后再以 system-scope release 发布该段的 epoch；读取方用 matching epoch 的 acquire 和正确的槽区间决定可消费范围。整批粒度 0 复用 E021 最终门铃。[`code/segment.cu`](code/segment.cu) 提供 `active_range` 供设备消费者使用；本地 CQ 代理可直接调用 `planner.consume_sq(s,sq,epoch,cq)`。可将 `on_release(s, ranges, sq, epoch)` 传入 enqueue，在构图时为各段插入同流消费者或观察核。该回调是组图接口，生产运行无需 CPU 逐段参与。未满的最后一段只发布剩余槽，空输入发 0、超容发负数至最终门铃，两者无可消费范围。旧 epoch 的历史尾段保持不可消费。

## 时钟与对照

原始两遍各 1,024 条 p35 查询、每批 64 条。相同试验中依次比较整批及四种粒度 65,536、131,072、262,144、524,288。每组两遍次的每批有两次预热和七次随机交错正式样本。确认轮重新初始化进程和随机顺序。每次独立测量前写 64 MiB GPU 缓冲并等待，所需预处理、CPU 校验和该缓冲操作均在计时外。

每个正式样本始终采两张独立 CUDA 图，并轮换二者的先后次序。

- **带时标图**首核写设备 `%globaltimer`，整批路径在原 E021 publish 的第二道系统 fence 后读同一计时器；分段路径在该范围可见且系统 fence 完成后把时戳写入相应槽。所有带标时图还在全部节点（含固定容量的空尾节点）之后用同一末核写入全图终止时戳。原始时戳以纳秒为单位换算到微秒，保留相对图首的累计读数。`first_us`、`last_ready_us`、`graph_end_us` 和每一条 `ready_us` 均来自该设备时钟。
- **生产图**保留每段真实 SQ 写入、范围账本、release/fence 与最终门铃。它省略图首、图尾时钟核和中间时戳存储。整批生产图调用原 E030 标记、计数、扫描、emit 和 publish 原核。每个 batch、grain、trial 均另测这张图的 `production_event_us` 和 `production_wall_us`，用于分析生产总成本及测量扰动。

`total_us` 和 `event_us` 为同一个带标时图的 CUDA event 首尾间隔，包含由固定容量构图产生的尾部空节点。可见的最后一段有独立的 `last_ready_us`；`graph_end_us - ready_us` 给出每个真实发布点至整图末端的同钟间隔，`graph_end_us - last_ready_us` 给出有效尾段之后的图执行尾部。整批对照也保留末端测量核，便于消去共同标记成本。主机墙钟计至 CUDA 完成。GPU 同一全局计时器与 CUDA event 的采样边界不同，原始数据保留两种口径。

生产临时增量为每段一个 16 B 账本和包含尾端项的 4 B/项物理块边界数组。每个槽的四种增量依次为 324、164、84、44 B；整批为 0。测量时另有 8 B/项的时戳；完整服务的 W2 预算另计两份在途生产者和同一份 E030 已驻留静态索引。

## 验证与输出

每批和每种粒度均另执行一张不计费的验证序列。在每次发布和下次 emit 之间插入 GPU 观察核，对照 E025 的页和掩码检查刚发布的区间，检查后续的 SQ/页/slot 仍保留哨兵，且后续门铃尚未携带当前 epoch。立即让端点消费该范围，逐条检查 CQ。最后将真实输出逐元素与预期页、掩码、地址、槽、epoch、CQ 及全体 7.5M 个 slot 条目核对。批内真实向量距离与有序 top-10 在协调者的独立打分运行中核验。

- `timing.csv` / `releases.csv` 以 `batch,trial,grain` 关联。每个 release 记录 0-based ordinal、起始及独占尾槽、累计 `ready_us` 与 epoch。
- `checks.csv` 保存工作量、prefix_errors、CQ 数、全部页/掩码/槽/描述符/门铃/完成的 SHA-256。SQ 完整哈希含每次审计专用 epoch；地址哈希可直接跨臂比较。
- `boundaries.json` 保留 capacity=9、grain 为 0 和 4 时，对 9、4、0、超容 10、5 个实际页的连续 epoch 测试。它检查下降长度、旧尾段、空、真正的超容拒绝、整段与尾段。CPU 独立区间验证另覆盖 52 个随机、全空及非均匀物理块/粒度组合。
- `summary.json` 保存设备、版本、布局哈希、显存、索引与各粒度的生产/测量开销。

从仓库根目录加载 E030 图环境，协调者使用 E031 的 record.py 封存源码并持锁。GPU 入口和参数如下，正式确认轮在新的运行中附加 `--reverse`。

```sh
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B experiments/E031_spann-segment-submit/code/record.py RUN_ID gpu \
    .venv/bin/python -B experiments/E031_spann-segment-submit/code/gpu.py '{raw}'
```

`--smoke` 取两遍首批；`--boundary-only` 只跑边界。系统级令牌与同流 CUDA 代理已提供可实验的软硬件接口，真实 HBF 的可见性仍取决于平台和控制器协议。

正式 GPU 启动前的纯主机编译检查使用系统 NVRTC 将 segment.cu 连同它调用的 E008/E030 设备函数编译为 SM89 本地 CUBIN，编译返回 0，包含共同图尾时戳的版本大小为 41,336 B。

gpu-smoke-001 在首个计时批的图尾检查停止。初版要求相邻两个 GPU 核的全局时钟读数严格递增，该轮未保存失败时绝对读数。修订后每次带标时图先在计费外清空时戳，接受末段与图尾同一硬件 tick 的 0 ns 尾差，拒绝缺失或任何倒序。原始 CSV 另存共同起点、各 release、图终点的绝对纳秒及 `graph_end_same_tick`。失败时完整输出批号、trial、粒度、epoch 和时戳数组，不会自动截取或修平数据。

重试 [gpu-smoke-002](results/gpu-smoke-002/run.json) 的十个正式样本包含三次精确同 tick。例如第一批 G=524,288 时末段发布和图末均为 292.864 µs，所有时钟与各前缀均通过核验。两批真实路由的独立消费者见 [live-001](results/live-001/run.json)。该时刻表示 GPU 发布可见，HBF 实际首发、完成和整批服务另见 T102 回放。

## 两轮正式 GPU 结果

[主轮](results/gpu-001/run.json) 与 [独立确认](results/confirm-001/run.json) 均完成 32 批、五种粒度、七个正式样本，共各 1,120 对图计时。下表为每批取中位数后对 32 批求平均，单位为 µs。首段列取同一 GPU 时钟的 `first_us`，全图列采用不含时戳的 `production_event_us`。

| 粒度（唯一物理页/段） | 主轮首段 | 主轮整图 | 确认首段 | 确认整图 |
| --- | ---: | ---: | ---: | ---: |
| 整批 | 282.69 | 287.09 | 281.54 | 287.44 |
| 65,536 | 93.60 | 361.96 | 92.70 | 360.16 |
| 131,072 | 104.10 | 323.15 | 103.14 | 322.37 |
| 262,144 | 128.77 | 304.96 | 127.62 | 304.96 |
| 524,288 | 186.56 | 297.55 | 185.50 | 298.04 |

确认轮基准峰值为 848,363,520 B（含对照资源），每批每个粒度均通过前缀与后续空槽校验。32 批中小粒度提供更早的首段，同时增加整图开销；HBF 是否能利用该时间，以同批资源门控的服务回放为准。
