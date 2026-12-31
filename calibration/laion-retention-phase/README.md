# 同一刷新在 IVF 与图搜索的哪个阶段发生

LAION 1M，512 维 FP32，500,000 个原地址 4 KiB 页，1,984 个已编程块。RTX 4060 Laptop 运行原生 IVF 和图搜索的 q0，每个工作负载使用三个独立全库映像。保留独立驻留 CUDA 参考的计算间隔和页组首次出现次序，实际候选集、图的 24 轮有序 beam、每页返回字节哈希及最终有序 Top‑10 均在运行中核对。两通道、每通道两 die、每 die 16 bank、8 个前台页框。介质 tR、tPROG、tBERS 分别为 2.72、20、100 µs。所有工况关闭按读取次数触发的刷新与热节流。

按 OCP 表 33 选 85°C 上电保持 24 h。主机提前 10 ms 排巡检，作为这次试验的策略输入。新写对照有零次搬移；另外两组只调整块 0 起始时的等效年龄，使它应在查询开始后 1 ms 或 8 ms 进入巡检。查询后推进到至少 9 ms，再单独排空维护。早、晚两组最终均完整搬移块 0 一次，各发生 256 次复制感测、256 次成功页编程、一次擦除，并在寿命截止前发布。相同的总维护量可以有很不相同的前台表现。[OCP §9](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=106) · [主机的同 die 调度职责](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118)

| 路径 | 新写时的媒体等待 ms | 1 ms 时巡检 | 8 ms 时巡检 | 各组交付页 |
|---|---:|---:|---:|---:|
| IVF，40 个 probe，256 个候选 | 0.109863 | 0.109848 | 6.213868 | 256 |
| 图，24 轮 | 0.866006 | 6.979227 | 0.866006 | 1,936 |

IVF 首组请求约在 7.956 ms 就绪，早巡检已在 7.148 ms 结束，晚巡检和请求等待窗口重叠 6.149 ms。图的首组在 0.671 ms 就绪，早巡检与其请求等待窗口重叠 6.143 ms，晚巡检在新写对照的查询结束之后才开始。这里的重叠取逐轮页组从发令到最后一页返回的时间窗与实际迁移区间的交集，包含等待其他 die 的时间。模型中 query 从开始到答案的时钟分别为 IVF 8.140135/8.140120/14.244140 ms，图 2.944886/9.058107/2.944886 ms。GPU 间隔来自驻留参考，主机进程墙钟、安装、查询后维护排空均另计。单条查询的两个定向到期时刻不足以估算峰值吞吐或线上 P99。[真实 CUDA 运行和配置](result.json) · [逐页时间与原始 NAND 事件独立核算](independent.json)

**复算。** 时间和输入核验可在普通 CPU 完成。完整 CUDA 复跑需要完整 LAION 原始映像，索引和 GPU 运行环境。运行库复用现有全库图/IVF 程序。逐页核对原库哈希、独立驻留参考哈希和在线传给 GPU 的字节；离线核验器再从原始日志核对每轮被访问的页、源页 0–255 的感测、备用块顺序编程、映射提交及各程序的媒体等待时间。

```sh
.venv/bin/python calibration/laion-retention-phase/check.py calibration/laion-retention-phase build/laion-ivf/data/base.npy
. build/hbf-ftl-audit/laion-cuda-closure/env.sh
.venv/bin/python calibration/laion-retention-phase/replay.py \
  build/hbf-ftl-audit/powered-index-build/rolling_page_server build/laion-ivf \
  build/hbf-ftl-audit/query-open-scratch build/hbf-ftl-audit/retention-phase-rerun
```
