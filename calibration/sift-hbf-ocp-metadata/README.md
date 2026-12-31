# 真实 SIFT1M 索引元数据读取触发的 OCP 整块重放

第一条查询读取 IVF-PQ 倒排列表页或 DiskANN 入口邻接页时，在该页第一次成功 NAND 感测注入一次 CECC。配对对照使用相同二进制、镜像、前台读次序及阈值，仅省略该注入。响应 5/2 在两条路径均成功交付，主机从完整镜像向原导出块顺序写入 256 个 4 KiB DLU。[逐条与汇总](result.json) · [OCP HBF v0.7 §5.7](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=63)

| 索引和搜索 | 四查询元数据 / 向量页 | q0 服务无告警 / 有告警，ms | 增加，ms | q0 的等待发生处 | 官方 Top10 命中 |
|---|---:|---:|---:|---|---:|
| Faiss IVF1024，残差 PQ16×8，8 簇、重排 256 条向量 | 250 / 1,006 | 0.130868 / 5.462057 | 5.331189 | 读取首批列表，其他所需列表页等待其 die 可用 | 36/40 |
| 原生 DiskANN 图，beam 2、最多 16 轮 | 124 / 3,133 | 0.446982 / 5.775390 | 5.328408 | 入口邻接页正常返回，随后依赖其 ID 的向量读取等待 | 30/40 |

告警以后的 q1–q3 仍按原顺序访问同一服务，两种处理的三条服务时间逐皮秒一致。四条查询完成后维护均已排空。上述结果适用于一次强制定址告警和给定器件时序。四查询并未估计自然告警率、分位延迟或包含主机评分的生产响应时间。

IVF 将 1,024 个粗质心和 PQ 码本保留在主机，基于设备返回的 16 B 压缩码和 8 B ID 计算完整的 39,582 个 ADC 距离。同一原生 Faiss CPU 索引逐 ID 验算全部近似分数，四个有序前 256 均相等，再从返回的 FP32 页作整数平方 L2 重排。图搜索每轮评分依赖设备返回的 FP32 页，父节点的邻接由实际返回的 32 槽记录解析；原始图文件只用于比对。逐轮校对父节点、有序候选前沿、最终返回，逐页校对原独立实验归档的 SHA-256。[原生 Faiss 基准](../sift-hbf-ivfpq/README.md) · [原生 DiskANN 基准](../sift-hbf-adjacency/README.md) · [在线两条搜索路径](run.py)

设备采用原元数据实验的 2 通道 × 每通道 2 die × 每 die 16 bank，每页 4096 B，每块 256 页。tR/tPROG/tBERS 分别为 2.72、20、100 µs；8 个帧、一个 HBM 栈。两臂均用严格物理感测阈值 1024；实际搜索不会触及它。IVF 的目标逻辑页为 132454，在通道 0、die 1、bank 3 的块 8 内；图目标为 134938，在通道 0、die 0、bank 13 的块 8 内。两者首个通道内 DLU 分别为 65555、65549，每写一页递增 32。独立核验读取 FG、告警、NAND、主机写入和发布事件；确认原物理块一次擦除、全部 256 次顺序完成的编程、刷新期间同 die 无额外感测和零源拷贝读。每个刷新在 HBM 额外读取 1 MiB，16 lane 合计 32,768 个 32 B burst；查询本身的 4 KiB 传输单独记账。[独立核验](check.py)

建模使用完整前台逻辑块镜像，所有真实向量和索引页按旧镜像核对，其余页显式使用逐地址 SHAKE-256 填充。IVF 共 576 个完整块，603,979,776 B；图共 640 个完整块，671,088,640 B。两臂均在阶段计时和计数后，从原主机地址实际读取目标块全部 256 页；IVF 含 99 个真实列表页及 157 个域外填充页，图含 256 个真实邻接页，每页字节均等于独立参考。四个档案均保留这 256 次读取的逐页 SHA 与压缩原生事件。[IVF 镜像](ivfpq-image.json) · [图镜像](graph-image.json)

从仓库根目录运行，使用原 IVF-PQ 和邻接实验已经准备的 SIFT 数据及全库镜像。固定服务器二进制 SHA-256 为 215959560f278ea49bed431a0058bbf27b9f91ada3633b915eed27e482e6fe80。默认独立核验使用本目录已归档事件、上游逐页账本及完整媒体参照，使用 --refresh-traces 会从原始运行日志重新压缩。

```bash
sift_py=/home/kexin/browsecomp-1p5b/venv/bin/python
for mode in ivfpq graph; do
  "$sift_py" calibration/sift-hbf-ocp-metadata/images.py "$mode"
  for arm in clean cecc; do
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$sift_py" calibration/sift-hbf-ocp-metadata/run.py "$mode" "$arm"
  done
done
.venv/bin/python calibration/sift-hbf-ocp-metadata/check.py
```
