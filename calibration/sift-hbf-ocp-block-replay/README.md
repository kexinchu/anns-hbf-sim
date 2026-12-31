# SIFT1M 单次 CECC 后的两种主机刷新策略

真实查询 q0 在首次读取一个指定向量页时收到设备端纠错状态 0x5/2。两种主机策略走相同的 EventLab 和 HBM 实现。一个策略从源 NAND 复制已编程的前缀，在主机备用槽发布新映射；另一个从完整主机镜像向同一导出块依 OCP §5.7 顺序写回 R3 个 DLU。另各跑一次无告警控制。IVF 使用常驻粗路由，DiskANN 邻接在主机，以下为已发现候选所需的全部向量页。完整索引读取放在另一项实验。所有计时都从镜像就绪后开始，止于查询最后一个向量页完成 HBM 暂存。主机 CPU 计算距离的墙钟时间单独于模型时钟。[OCP 第 5.7 节](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=63) · [冻结的检索与真值](../sift-hbf/README.md)

| 查询 | 返回页 / 前沿 | 无告警，前缀 / 整块 ms | 有告警，前缀 / 整块 ms | 程序页，前缀 / 整块 |
|---|---:|---:|---:|---:|
| IVF q0 | 256 / 1 | 0.105323 / 0.105323 | 16.374668 / 21.315736 | 183 / 256 |
| Graph q0 | 832 / 17 | 0.380134 / 0.380134 | 7.158968 / 21.672532 | 61 / 256 |

- 真实查询在每个模式均复现候选前沿、返回字节和有序 Top-10，对官方精确 Top-10 分别命中 4 和 8 项。图的 832 次返回涉及 826 个不同页。刷新后另从受影响块回读两个原请求地址，比对原始字节。
- 按 16 通道、每通道一个 die、每 die 16 个 bank、1 MiB 块配置，两个告警都在通道 11。首次出错的全局页分别为 235 和 15,467。独立计算的通道内首 DLU 分别为 14 和 6。两组均写了整整 256 个 4 KiB DLU，步长为 16。在此无编程故障的实验上，原来导出的块与后端物理块均保留，发布时版本加一。
- 每次整块维护有一次 2 ms 擦除，256 次程序介质区间各为 75.256 µs，其中输入的 tPROG 为 75 µs。独立从事件相加得到共 21.265536 ms。加入发令、暂存和完成等剩余间隔后，从 START 到 COMMIT 分别为 21.303339 和 21.303214 ms。两次均没有从 NAND 读源块。每次读完整主机镜像经共用的 HBM 计入 32,768 个 32 B burst；有限暂存窗口按 lane 寻址，镜像持久化、从外部存储恢复及主机 DRAM 完整地址布局不在此路径。
- 前缀迁移则分别复制 183 与 61 页，实际源感测 182 与 61 次。完成时换到同 die 另一个导出 bank/block。这个策略可用于主机映射研究，§5.7 路径另行选择。地址几何、强制 CECC 和媒体时序都是本实验的明示配置；q0 的服务时间不可外推为延迟分布。

还对两条查询分别固定同一告警、地址、镜像、队列和 tR，只独立改变 tPROG（75/100 µs）与 tBERS（0.1/2 ms）。四个组合逐个实跑。两条查询的最后返回时刻均逐 ps 等于原时间加上 256ΔtPROG+ΔtBERS，点积所见的字节、实际感测与程序计数均不变。将 tPROG 增加 25 µs，查询恰好推迟 6.4 ms；将 tBERS 减少 1.9 ms，查询恰好提前 1.9 ms。这个斜率由当前串行块重放和这两条前台查询的依赖决定。多 die、不同队列和不能阻塞末页的后台工作可有不同斜率。[IVF 灵敏度](ivf-media-grid.json) · [Graph 灵敏度](graph-media-grid.json)

校验程序从归档原生日志读取实际主机地址、START/COMMIT、告警、程序与擦除事件，以请求 ID 配对起止时间，独立按 64 B 通道地址算出 L2，逐项核对主机 DLU 与 NAND 坐标、HBM 突发数量、前台同 die 排他及四组数据哈希。运行原程序还逐页比较媒体返回与 SIFT 原始字节，主机镜像中不属于语料的页有独立可复现的非零内容。[IVF 记录](ivf.json) · [Graph 记录](graph.json) · [独立核验输出](independent.json)

从仓库根目录复算，不需要 GPU 的冻结账本检查和需要 SIFT 输入的完整重跑分别如下。大镜像保存在 build 目录。发行版二进制 SHA-256 为 215959560f278ea49bed431a0058bbf27b9f91ada3633b915eed27e482e6fe80。

```sh
python3 calibration/sift-hbf-ocp-block-replay/check.py

for arm in ivf graph; do
  OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/sift-hbf-ocp-block-replay/replay.py --arm "$arm" --prepare-only
  OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/sift-hbf-ocp-block-replay/replay.py --arm "$arm" \
    --server build/hbf-ftl-audit/read-error-build/rolling_page_server
  OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/sift-hbf-ocp-block-replay/replay.py --arm "$arm" --media-grid \
    --server build/hbf-ftl-audit/read-error-build/rolling_page_server
done
python3 calibration/sift-hbf-ocp-block-replay/check.py
```
