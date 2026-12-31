# T098 · SPANN 的 GPU 页表与提交

## 工作负载与测量边界

读取 E016 的 E004 单副本物理行映射（按 E004 SHA-256 检查）和原始 p35 两遍路由；每批 64 条查询将保留列表转成与 E021 相同的 2,240 个 int4，空项的长度为零。正式的 32 个批次按 E020 owners-001 中的批次排列。默认将列表中的物理位置排序，沿用 E022 下游分段所用的 layout；`--layout original` 对应 E021 原始列表内顺序。排序只改变遍历顺序。所有参与配对的策略共用同一份 pos、meta 及输出缓冲。

每个策略将完整的 GPU 发页段捕获成 CUDA Graph。旧路径逐字使用 E008 的 `mark_pages/count_words/scan_blocks/emit_pages`、E013 的 `mask_rows` 和 E021 的 `submit_range/publish`。旧 span 包含重置 937,500 B 的位图、1,048,576 个 uint32 掩码，以及两次 posting 遍历。GPU 计时从发页 Graph 之前的 CUDA event 到发布 doorbell 之后的 event；另用主机时钟计时至同一完成点。每次试验前写 64 MiB GPU 缓冲并等待完成，超过该卡 L2 容量。按批预热后打乱策略顺序。主机准备 meta、验证、物理映射构造与索引构造都在计时以外。服务投影只应替换旧的页表、掩码及 SQ 生成成本。实际 HBF、在线 CAGRA、posting 分段和向量评分仍沿用原实验口径。

## 设备调用与内存

[`code/submit.py`](code/submit.py) 的 `FusedSubmit` 在构图前分配一次，调用者传入 E021 的 device meta、pos、pages、slot、masks、sq、bell 和 epoch。所有 CUDA 操作提交到当前流。计数存放在设备端，发核无需读回动态长度。代码适用于 30M 物理位置、每页四个 1 KiB 向量和 2,240 个 list 任务。在调用方分配的页/SQ 容量不足时，新版保留负的设备计数，拒绝发出描述符。

```python
plan = FusedSubmit()
with stream:
    stream.begin_capture()
    plan.enqueue(meta, pos, pages, slot, masks, sq, bell, epoch, span=True)
    graph = stream.end_capture()
```

每 32 个向量对应一个 uint32。每条 posting 将其物理行对应的 bit 原子置位。以四位为一页计算非零页数，256 个 word 为一组扫描；最终内核逐组按页序发出页号、槽位、行掩码以及 SQ，最后调用原始 publish。SQ 格式为 `[(page<<5)|(first<<3)|width, slot, 1, epoch]`，其余页不得访问对应 slot。可选的 `indexed_span` 用静态 posting 列表字索引替换置位步骤，和 fused 共用后续内核。原始 pos 仍供下游评分使用。

| 每个生产者的 scratch | 字节 |
| --- | ---: |
| old 位图 + local + 块扫描 | 1,878,668 |
| fused / indexed 行位图 + 块扫描 | 3,764,656 |
| 单生产者净增长 | 1,885,988 |

若 W2 每生产者原来各有一份完整临时空间，则双生产者多 3,771,976 B。若旧 local 为一份共享，双生产者多 4,709,476 B。两种新版共用相同的输出结构，包括两种应用可读的 pages、只在命中页有效的 slot、sidecar 和 SQ。indexed 的目录和 entries 共享一份，准确字节另见 `summary.json` 的 `index_components`。基准自身使用了一份公共输出和多臂对照 scratch，实验显存水位与完整服务的 W2 投影分别报告。

## 完整性检查

每批每臂在逐项核验前用哨兵填充输出和完整 7.5M 项 slot 表。对照 E025 old.pages.i32 和 masks.u8 中的 base 分区检查每个页号、行掩码、顺序、已分配槽、未分配槽、命令编码、宽度、epoch 和 doorbell。每种实际出现的掩码取一槽，另取首尾槽，用 E004 inverse 重建真实 FP16 页。抽样端点由设备描述符控制，将指定区间写入验证缓冲，逐字节检查原始向量及区间外哨兵。该步骤检测实际数据返回语义；完整搜索答案依赖保持原位件及前后端不变的 E025 既有结果。本轮本地计时覆盖发页段。

## 复现和产物

从仓库根目录，持项目 GPU 锁运行。smoke 取两个不同遍次的首个 B64，正式运行取两遍全部 32 批。确认轮在全新 raw 目录加 `--reverse`。在主实验原始目录创建前，协调者封存源码与配置。

```sh
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
flock build/laion-ivf/scale/data/30m.gpu.lock .venv/bin/python -B \
    experiments/E030_spann-fused-submit/code/gpu.py NEW_RAW_DIR --indexed
```

- `timing.csv` 保留所有样本的 pass、批号、trial、实际顺序、设备和主机时间（µs）、实际工作量和 epoch。
- `checks.csv` 保留每批各策略发页及抽样实向量校验的字节哈希和计数。
- `summary.json` 记录 layout、重复次数、预热次数、缓存条件、原始位置哈希、设备参数、显存、静态索引分项和编译输入 SHA-256。

## 验证记录

CPU 检查在 231,072 个 uint32 位图样本上逐 nibble 核对非零页位，覆盖低/高半字的全部 65,536 种组合及另 100,000 个随机字；3,663 组块前缀与 NumPy 参照一致。协调者的 [三路 smoke](results/gpu-smoke-001/run.json) 已运行两遍各一批，分别发出 954,440 和 954,462 页，全部页映射、命令和真实源向量抽样一致。静态索引 229,485,728 B，基准进程采样的整卡已用显存 802,226,176 B。[独立实时集成](results/live-001/run.json) 还从原始 CAGRA 路由获得两个批次，核对 954,712 和 925,689 页以及每个 CQ 的 epoch。正式性能使用全 32 批的独立采集和复测。
