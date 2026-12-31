# SIFT1M 上的 IVF 与图搜索读扰回放

用 TexMex SIFT1M 的标准查询 0、1、2、3 测试完整 HBF 搜索数据路径。每个库向量是 128 维 FP32，与 LAION 的 512 维不同。100 万条原始向量共 512,000,000 字节，以原顺序写入全部 125,000 个 4 KiB 页，每页恰好容纳 8 条向量。原始 fvecs 的 100 万行逐行与用于装盘的数组核对。每个配置都会打开同一个完整映像；其物理布局包含 512 个已有数据的块。[数据及索引指纹](result.json) · [SIFT1M 公共数据描述](https://www.tensorflow.org/datasets/catalog/sift1m)

**两条搜索路径。** IVF 的 1,024 个质心沿用先前的 CPU 几何，Faiss 在独立的 10 万条 learn 描述符上训练 15 轮；逐向量的簇分配和质心都与既有指纹相同。每个查询打开最近的 8 个倒排表，使用驻留的 32 个等间隔 uint8 坐标初筛，再从 HBF 读入最接近的 256 个候选，以原始 128 个坐标计算精确 L2。这个有限候选的实现是本次选择的测试配置。图分支读取已归档、由 DiskANN 构建的 100 万节点图，含 27,810,716 条边，最大出度 32。从节点 123742 启动，每轮在已有候选前 64 名中展开至多 2 个尚未展开的父节点，共 16 轮。下一轮的排序消费本轮 HBF 页的字节，图边、IVF 路由码与质心驻留于主机。每次搜索均与直接取全库驻留向量的同算法逐轮比较候选 ID 及最终有序 Top-10。[构建与装盘](prepare.py) · [两条搜索的实现](replay.py) · [DiskANN 图索引背景](https://www.microsoft.com/en-us/research/publication/diskann-fast-accurate-billion-point-nearest-neighbor-search-on-a-single-node/)

**计时口径。** 每个方法从冷服务按顺序执行四个查询，查询间保留计数、缓存与进行中的维护。X=0 关闭读扰触发，X=262 为刻意加速的严格策略；一个 256 页已编程块保留 256 次自身搬移感测后，有 6 次普通感测额度。未填满的块以实际已编程前缀计提。设备使用 2 个通道、每通道 2 die 和 2 条核心链路、每 die 16 bank、每 die 3 个备块、Grade 1 与 8 个前台帧。读、写和擦除的基本介质时间为 2.72、20 和 100 µs。表内为随搜索依赖同步推进的 HBF 前台服务时间；CPU 索引、评分、客户端协议的墙钟时间均未计入。末个查询结束后单独排空维护，因此后台迁移总数包括最终排空的工作。

## 配对结果

| 方法 | q0，X=0 / 262，ms | q1，ms | q2，ms | q3，ms | 官方 Recall@10 | X=262 块搬移 |
|---|---:|---:|---:|---:|---:|---:|
| IVF，256 候选重排 | 0.107 / 0.107 | 0.107 / 6.246 | 0.106 / 0.106 | 0.102 / 18.504 | 19/40，47.5% | 10 |
| 图，16 轮展开 | 0.388 / 31.109 | 0.393 / 160.171 | 0.391 / 270.796 | 0.316 / 252.333 | 30/40，75.0% | 273 |

IVF 每组共返回 1,004 个页，图每组共返回 3,133 个页。严格保护下，IVF 总计复制并编程 2,560 页；图复制并编程 69,888 页，对应 69,885 次实际复制感测。两者都逐擦除周期核对，峰值为 262，超过预算的感测数为零。这些量解释了为何在刻意触发维护的条件下，图的逐轮等待可由维护主导。两条路径的召回不同，IVF 的 q2 在两个工况都遗漏全部官方 Top-10，不能据这张表给两种算法排序。所有有序答案都与相同算法的全内存执行逐项一致。[逐查询和物理计数](result.json) · [图的严格保护记录](graph-x262.json)

独立核验器从原始 fvecs 全扫描，每条查询的 100 个官方近邻距离均与精确前 100 距离相同，4 条查询的第十名均无距离并列。它还独立重算了四个工况下 8,274 次完整 4 KiB 页的内容哈希。一次前台页返回可能命中已有设备缓存，因此返回数和原生 NAND 感测数分别记录。[独立核验结果](independent.json) · [核验器](check.py)

## 复算

从仓库根目录运行。准备步骤需要 Faiss CPU 1.16.0、NumPy、原始 TexMex 文件以及已构建的 DiskANN 图。现有工作区的 Faiss 包缓存可通过下面的进程局部路径使用。后台严格保护工况会实做块搬移，运行时会写临时 NAND 事件轨迹，结束时从物理事件重新核算计数。

```bash
sift_data=/home/kexin/DAC-2027-archive-20261211/data/sift
sift_scratch=build/hbf-ftl-audit/sift-1m-check
sift_faiss=/home/kexin/.cache/uv/archive-v0/wfNLPn62LSRSvwDY
PYTHONPATH="$sift_faiss:/usr/lib/python3/dist-packages" OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/sift-hbf/prepare.py "$sift_data" "$sift_scratch"
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/sift-hbf/replay.py --data "$sift_data" --scratch "$sift_scratch" --out /tmp/sift-hbf-repeat --jobs 4
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/sift-hbf/check.py --data "$sift_data" --out /tmp/sift-hbf-repeat
```
