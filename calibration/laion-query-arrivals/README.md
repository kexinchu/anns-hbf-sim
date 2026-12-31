# 两条真实 ANNS 查询在不同到达时刻竞争同一 HBF 服务

同一百万个 LAION 向量、相同的 CUDA 前沿和计算间隔下，同时到达的 IVF q1 将图 q0 的模拟响应从 2.935191 ms 推迟到 3.036516 ms。按 X=261 预留读扰迁移额度时，图查询单独运行需要 27.490276 ms。若 IVF 提前 100 ms 到达且早已结束，同一图查询仍需要 58.162769 ms，实际复制次数由 4 增至 9。已完成查询留下的物理读计数会改变下一条查询的刷新负担。把同时到达的两条查询与冷启动的单查询直接相减，会把这部分负担也算成即时争用。[配对结果](result.json)

| 查询到达与首轮次序 | X=0 IVF，ms | X=0 图，ms | X=261 IVF，ms | X=261 图，ms | X=261 提交迁移数 |
|---|---:|---:|---:|---:|---:|
| 各自在全新服务单独运行 | 1.243386 | 2.935191 | 1.243386 | 27.490276 | 0 / 4 |
| IVF 在 0 ms，图在 100 ms | 1.243386 | 2.935134 | 1.243386 | 58.162769 | 9 |
| 两条查询在 0 ms 到达 | 1.243460 | 3.036516 | 1.243460 | 58.264151 | 9 |
| 首轮同一时刻就绪，先交 IVF | 1.243386 | 3.047395 | 1.243386 | 58.275030 | 9 |
| 首轮同一时刻就绪，先交图 | 1.295758 | 2.980195 | 1.295758 | 58.207830 | 9 |

最后两行保留完全相同的查询到达时刻，IVF 为 0 ms，图为 0.410624004 ms。于是两份首轮页组都在 1.076735988 ms 就绪，唯一干预是同一时刻的 OFFER 先后顺序。先交图让图快 67.200 µs，同时 IVF 慢 52.372 µs。无触发时，独立将每个仅出现一次的页从 OFFER 匹配到实际前台发令，先交图将 IVF 的平均发令等待从 56.256 µs 提高至 108.724 µs。两条查询共用 3 个页；重复地址的 6 次请求在分配发令延迟时单列。[独立读回核查](independent.json)

## 回放和验证范围

- 每个配置新建完整 500,000 页、1,984 个已编程块的原地址映像。两主机通道，每通道两 die、每 die 十六个 bank，每块 256 页，每 die 三个备用块，共八个前台帧。tR、tPROG、tBERS 分别为 2.72、20、100 µs。X=0 关闭读扰触发。X=261 严格模式为完整块预留 256 次迁移感测，当前台配额累计用完即搬迁。每个双查询开启组都由实际 NAND 轨迹核对出 2,304 次复制感测、9 次发布，单一擦除周期峰值为 261。
- IVF q1 使用原生 40 个 probes 归档的 256 个候选 ID。图 q0 每轮先用已返回的 FP32 向量算距离，按有序 beam 选两个未展开父节点，再从真实 64 度邻接表生成下一轮。逐轮核对 256 个含展开标志的 beam 键、候选全集及所需的原始页集合。归档原生页序用于控制同轮发令顺序。前一轮的全部页实际到齐，再经过冻结的评分、合并、下一轮生成间隔，才允许 OFFER 下轮。12 个配置共收回并按原始 FP32 库逐字节核对 21,920 个完整 4 KiB 页。每次有序 Top‑10 都与原生 CUDA 答案、全库真值一致。[逐阶段输入](frozen-cuda-timing.json) · [图的原生前沿及 beam](../laion-cecc/graph-exact-resident.json.gz)
- 表中数值从查询到达计到答案完成，包含冻结的 CUDA 计算间隔和本轮实际模型返回页的等待。各查询的计算间隔允许相互重叠。本实验没有运行新的 GPU 工作，也没有为查询间 GPU 排队增加服务时间。两条固定查询的有限到达模式用于验证控制器响应、次序和历史状态的影响，对线上查询 P99、稳态 QPS 或实物 HBF 延迟不作估算。保护阈值为触发迁移而加速。12 次服务器初始化、查询和检查的墙钟时间逐例保存在 JSON 中，合计约 609 进程秒，实验并行执行。

## 复算

在仓库根目录运行。Release SHA256 为 `dec2ba91bbf1d646bde3a33a8aeb5ff25cc64b32b0c3b03844b778cd2f99d4b3`。原数据位于 `build/laion-ivf`。独立检查可直接使用本目录归档的指令、返回和 NAND 时间线。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/laion-query-arrivals/check.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/laion-query-arrivals/replay.py \
  --server build/hbf-ftl-audit/open-service-build/rolling_page_server \
  --archive build/laion-ivf --scratch build/hbf-ftl-audit/query-open-scratch \
  --out build/hbf-ftl-audit/new-query-arrivals --jobs 3
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/laion-query-arrivals/check.py \
  --archive build/laion-ivf --out build/hbf-ftl-audit/new-query-arrivals
```

每个工况的 JSON 记录每轮提交、首个和最后一个页返回、完整查询时刻、FTL 计数和物理账本。相应的 `*-pages.tsv.gz` 记录逐页标签、轮次、就绪时间及内容 SHA256，`*.trace.gz` 保留该工况完整的工作阶段设备轨迹。
