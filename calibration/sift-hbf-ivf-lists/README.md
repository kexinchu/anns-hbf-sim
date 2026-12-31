# SIFT1M 的 IVF 列表放在哪里

在 100 万条原始 SIFT 向量、1,024 个质心和同样的查询上，将 8 个命中倒排表的 ID 与粗筛码从主机移到 HBF，四条查询要多取 400 个 4 KiB 页。关掉读扰刷新、列表从新区间对齐开始时，四条查询设备服务时间合计从 0.423 ms 增至 0.597 ms，增加 41.32%。两组的 256 个有序重排候选和最终答案逐条相同。[主实验数据](result.json)

## 搜索与物理数据

质心、每张列表的起始页和长度驻主机。质心由先前的 SIFT1M 实验从独立的 10 万条 learn 向量训练，沿用相同的全库分簇。每个查询按质心距离选 8 张表，在其中所有条目上计算近似距离，再选 256 个候选，取 HBF 原始 FP32 向量计算精确平方 L2，返回前十名。粗筛码由原始描述符的第 0、4、…、124 维组成，恰好可以存成 32 个 uint8；查询也在同样的 32 维上评分。这个评分函数没有训练子码本。[原搜索基线](../sift-hbf/README.md)

每张列表自 4 KiB 页边界起始，连续保存该表的全部 32 B 码字，再保存同顺序的 8 B 有符号整数 ID，最后一页补零。这与 Faiss 将 coarse quantizer 和 `InvertedLists` 分开的设计相符，后者的接口暴露独立的定长码和 64 位 ID 数组。页布局与这项实验的评分函数由我们选择。[Faiss 倒排表与扫描器说明](https://github.com/facebookresearch/faiss/wiki/Inverted-list-objects-and-scanners)

两组均预编程全部 125,000 个向量页和 10,266 个列表页。全部列表占 40,000,000 B 有效载荷，页对齐另占 2,049,536 B。驻主机组在计时前装入这 42,049,536 B 的列表副本；设备列表组实际从 HBF 取页后解析。两组共用相同的解码与评分。所有命中列表的地址在质心路由后均已知，因此一起提交到有 8 个前台缓冲的设备。8 张列表读完并产生最终重排候选后，才提交原向量页。此次约定每次取完整 4 KiB；OCP §5.3.1 说明 AXI 以 64 B 为粒度并定义了整页的取法。实验按原生模拟器供页计时，未单独计入主机 CPU、AXI 命令封装或物理主机内存访存。[OCP v0.7.0，第 56 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=56) · [闭环实现](replay.py)

## 各查询工作量

| SIFT 标准查询 | 命中表中的条目 | 设备列表页 | 原向量页 | 命中官方 Top-10 |
|---|---:|---:|---:|---:|
| 0 | 7,984 | 81 | 256 | 4 |
| 1 | 10,071 | 102 | 255 | 6 |
| 2 | 9,102 | 92 | 251 | 0 |
| 3 | 12,425 | 125 | 242 | 9 |
| 合计 | 39,582 | 400 | 1,004 | 19/40 |

每个工况从冷设备按固定顺序处理这四条查询，设备缓存和刷新状态跨查询保留。所有配置结束时排空维护，再统计提交的迁移。X=262 为刻意加速的严格读扰工况，256 页满块预提 256 次搬移感测，剩 6 次普通感测。模拟基本介质读、编程、擦除时间分别为 2.72、20、100 µs。四条顺序查询只给出工作量和成对服务时间，不能估计 P99 或吞吐。

## 列表与向量是否共用可擦除块

三种布局保留同一页内容和字节顺序。第一种从新块组的逻辑页 131,072 开始放表。第二种从 125,000 页起紧接原向量，列表填满了 64 个向量末尾块。第三种从新块组的 131,080 页开始放表，位移 8 页，使其每个列表页所用的 channel、die、bank 都与紧接布局相同。每种布局内的主机组与设备组使用逐字节相同的映像和相同的逻辑页地址文件。[跨布局复核](comparison.json)

| 列表布局 | 关闭刷新，驻主机 / 设备，ms | X=262，驻主机 / 设备，ms | X=262，额外等待 | X=262，设备组迁移的纯向量 / 共用 / 纯列表块次数 |
|---|---:|---:|---:|---:|
| 独立块，起始页 131,072 | 0.423 / 0.597 | 24.964 / 25.138 | 0.175 ms | 10 / 0 / 0 |
| 紧接向量，起始页 125,000 | 0.423 / 0.597 | 24.964 / 92.661 | 67.698 ms | 10 / 36 / 0 |
| 独立块，匹配紧接布局的通道、die 和 bank | 0.423 / 0.597 | 24.964 / 25.138 | 0.175 ms | 10 / 0 / 0 |

紧接向量时，共用的 64 个块均有 256 个已编程页。给列表分配独立块时，64 个专用块的已编程前缀为 160 或 161 页。相同的 400 次列表读取在紧接布局额外触发了 36 次共用块搬移。设备组总计 92.661 ms 分为列表阶段的 49.324 ms 和向量重排阶段的 43.338 ms；纯向量块在驻主机组和设备组都搬移了 10 次。匹配 channel、die、bank 后，独立块的额外等待仍只有 0.175 ms。关闭刷新时，紧接布局与匹配布局的额外等待均为 174.576875 µs。此差异体现当前模拟器在 X=262 的逐块保护与分区方式的交互。[紧接布局](append/result.json) · [匹配布局](matched/result.json)

独立核验从原始 fvecs 读出坐标，以原始描述符第 0、4、…、124 维重建评分码，并从完整索引顺序重建 ID。它核对几何指纹、全部实际返回页的 SHA-256、两阶段提交依赖、所选列表、256 个有序候选和有序前十名。三个布局共核验 14,448 次页返回，48 组查询结果都与原始数据重算一致。[独立核验](check.py) · [跨布局对照](compare.py)

## 复算

运行根目录下的以下命令，使用先前 SIFT1M 实验生成的几何、装盘映像和原生模拟器。实验大文件保存在 build 暂存目录，逐页摘要与逐查询结果另行保存。[先前实验的数据准备](../sift-hbf/README.md)

```bash
export OPENBLAS_NUM_THREADS=1
.venv/bin/python calibration/sift-hbf-ivf-lists/prepare.py
.venv/bin/python calibration/sift-hbf-ivf-lists/replay.py --out /tmp/sift-ivf-lists
.venv/bin/python calibration/sift-hbf-ivf-lists/check.py --out /tmp/sift-ivf-lists
sift_append=build/hbf-ftl-audit/sift-ivf-lists-appended
.venv/bin/python calibration/sift-hbf-ivf-lists/prepare.py --append --scratch "$sift_append"
.venv/bin/python calibration/sift-hbf-ivf-lists/replay.py --scratch "$sift_append" --out /tmp/sift-ivf-lists/append
.venv/bin/python calibration/sift-hbf-ivf-lists/check.py --out /tmp/sift-ivf-lists/append
sift_matched=build/hbf-ftl-audit/sift-ivf-lists-matched
.venv/bin/python calibration/sift-hbf-ivf-lists/prepare.py --match-lanes --scratch "$sift_matched"
.venv/bin/python calibration/sift-hbf-ivf-lists/replay.py --scratch "$sift_matched" --out /tmp/sift-ivf-lists/matched
.venv/bin/python calibration/sift-hbf-ivf-lists/check.py --out /tmp/sift-ivf-lists/matched
.venv/bin/python calibration/sift-hbf-ivf-lists/compare.py --root /tmp/sift-ivf-lists
```
