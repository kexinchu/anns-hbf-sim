# SIFT1M 上严格感测阈值与原导出地址整块重写

同一批 128 条 SIFT1M 查询按原顺序送入一台持久化的 EventLab 服务，以每条实际返回的向量页驱动 IVF 重排或图遍历。IVF 的路由和 32 维筛选特征、图的邻接记录均在主机，两个算法都使用完整 FP32 向量计算最终距离。每个算法覆盖一百万条真实向量。参考答案、前沿和每次返回的页面均独立校对。[查询与返回](run.py) · [独立核验](check.py) · [完整结果](result.json)

| 方法与物理阈值 | 实际返回页 | 物理普通感测 / 峰值 | 刷新 / 页编程 | 前台服务 P50 / P99，ms | 构造到达至完成 P99，ms | 官方 Top10 命中 / 1280 |
|---|---:|---:|---:|---:|---:|---:|
| IVF，336 | 32,509 | 32,389 / 100 | 0 / 0 | 0.058484 / 0.058791 | 1.092248 | 735 |
| Graph，336 | 96,079 | 93,959 / 336 | 3 / 768 | 0.213447 / 21.504507 | 43.886568 | 1,090 |
| IVF，80 | 32,509 | 32,389 / 80 | 15 / 3,840 | 0.058491 / 21.356181 | 213.940071 | 735 |

旧的严格策略在刷新时从 NAND 拷贝每个已安装前缀，同时为这些感测预留阈值额度。X336 的旧 IVF 有 15 次刷新，服务 / 构造到达 P99 为 22.152465 / 221.923439 ms。旧 Graph 有 823 次刷新，两项 P99 为 176.907213 / 10009.296962 ms。新策略从主机读取完整块镜像，在原导出地址逐页重写，因此为刷新所需的 NAND 源感测预留为零，普通感测可至 X。两策略在 X336 的差距同时包含触发频率和搬移路径两项。作为压力对照，新 IVF X80 恢复了原 IVF X336 的全部 15 次提交及其所在查询，同时保留原地址顺序的 256 次写入。实际器件阈值尚未知。[旧策略与独立参考](../sift-hbf-service-distribution/README.md) · [OCP HBF v0.7 §5.7](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=63)

核验器从完整的前台发出/完成、NAND 感测和擦写、主机顺序写入及回执事件重建每块的感测历元。三组共 2,432 个前沿、161,097 次页面返回，未发生阈值越界。每次刷新恰有一次内部擦除与 256 次完成的原地址编程，零源拷贝读取。每次写入产生一个 4 KiB HBM 镜像读取，计入 128 个 32B burst；每次前台返回包含两个 4 KiB HBM 传输。Graph 的 3 次刷新合计新增 98,304 个 burst，IVF X80 的 15 次新增 491,520 个，16 个 lane 的闭合账均逐一核对。原数据域 125,000 个页的每个字节均和源 fvecs 核对，6,072 个域外页采用逐地址 SHAKE-256 填充；512 个原块合计需要 536,870,912 B 主机镜像。实验已备好主机镜像，成本未含其持续更新。[镜像审计](image.json)

设备几何为 16 通道、各一个 die、每 die 16 个 bank；每块 256 页；一个 HBM 栈、64 个前台帧。tR/tPROG/tBERS 分别为 2.72 µs、75 µs 和 2 ms。所有查询的设备内依赖顺序来自原生闭环服务。构造到达对每批从空系统开始，单一 FCFS worker，每 50 µs 到达一个 IVF 查询，或每 200 µs 到达一个图查询。逐条证明后续查询均在上一条完成之前已经就绪，因此单工服务的原始发出时刻和设备历史可逐条复用，响应时间等于原生完成时刻减固定到达时刻。上述 P99 取第 127 个有序值。该有限批的单工排队量取决于给定到达间隔；主机打分、应用开销及多查询同时在设备内执行均需单独测量。[原始归档参考](reference.json.gz)

从仓库根目录运行，先准备原 SIFT1M 及上游分布实验的输入。默认 checker 直接读取本目录的压缩事件和参考；使用 --refresh-traces 从本地完整原生日志重新生成并核对。新路径固定二进制 SHA-256 215959560f278ea49bed431a0058bbf27b9f91ada3633b915eed27e482e6fe80，每个旧对照文件的哈希随运行结果记录。

```bash
.venv/bin/python calibration/sift-hbf-ocp-distribution/image.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/sift-hbf-ocp-distribution/run.py ivf 336
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/sift-hbf-ocp-distribution/run.py graph 336
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/sift-hbf-ocp-distribution/run.py ivf 80
.venv/bin/python calibration/sift-hbf-ocp-distribution/check.py
```
