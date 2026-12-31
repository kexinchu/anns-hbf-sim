# 用 Faiss IVFPQ 的真实列表页完成 SIFT1M 检索

四个标准 SIFT 查询从 HBF 模拟器读回 Faiss 训练得到的残差 PQ 码和向量 ID。根据这些字节计算 ADC 距离，选出 256 个候选，再取原始向量重排。四条查询的有序 256 候选逐项等于原生 Faiss CPU 搜索。原始 PQ 前十命中 24/40 个官方近邻，重排后命中 36/40。[索引参数与所有工况](result.json)

## 索引、字节与搜索边界

Faiss 1.16.0 的 `IndexIVFPQ` 使用 1,024 个粗质心、16 个子量化器和每子空间 8 位码。沿用独立 10 万条 SIFT learn 描述符上训练的粗质心和原 100 万库向量的簇分配，在按固定种子选取的 32,768 条 learn 向量上训练 16 套残差码本，每套 256 个八维原型，聚类 15 轮。将原始库向量及其既有粗分配传给原生 `add_core`，由 Faiss 完成残差编码及 ID 插入。装盘逐表读取 Faiss 的倒排码和 int64 ID。每表按先码后 ID 连续保存，页尾补零。100 万条目有 24,000,000 B 有效载荷，占 6,371 个 4 KiB 页。原始 FP32 向量占 125,000 页，每页八条。[Faiss IndexIVFPQ 定义](https://faiss.ai/cpp_api/struct/structfaiss_1_1IndexIVFPQ.html) · [索引训练与媒体打包](prepare.py)

主机持有 524,288 B 的粗质心、131,072 B 的 PQ 码本和各表的地址、长度目录。每条查询先选 8 张表，一次将相应的列表页提交到 8 帧的前台队列，全部返回后按实际字节解析每条记录。每张表根据查询与粗质心的残差生成 16×256 个平方 L2 表项，依返回的 16 个子码查表求和。主机按 ADC 的实际前 256 个 ID 请求原向量页，再依返回的坐标精确排序。原生 `IndexIVFPQ.search` 仅在旁路核验中执行，并关闭预计算残差项以核对同一 ADC 表达式。[Faiss ProductQuantizer 的距离表定义](https://faiss.ai/cpp_api/struct/structfaiss_1_1ProductQuantizer.html) · [设备字节驱动的搜索](replay.py)

## 质量与时序

| 查询 | 前八表条目 | 原生 PQ 前十的官方命中 | 设备取原向量重排后的官方命中 | 原向量页 |
|---|---:|---:|---:|---:|
| 0 | 7,984 | 6 | 9 | 256 |
| 1 | 10,071 | 4 | 8 | 253 |
| 2 | 9,102 | 8 | 9 | 254 |
| 3 | 12,425 | 6 | 10 | 243 |

每个工况均按 0、1、2、3 的顺序执行并保留设备状态，合计取回 250 个列表页及 1,006 个向量页，逐个 ID 对照全部 39,582 个 ADC 分数。独立查表与 Faiss SIMD 累加的最大绝对差为 0.03125、最大相对差小于 3.1×10⁻⁷，所有查询第 256 与第 257 个原生分数差均超过 10。设备重排的有序答案也与从原始 fvecs 重排原生候选的结果完全一致。[完整精度与逐条时序](aligned-x262.json) · [核验结果](independent.json)

| 实际列表页布局 | 关闭读扰刷新，四查询 ms | X=262，四查询 ms | X=262 纯向量 / 共用块搬移次数 |
|---|---:|---:|---:|
| 从新块组的第 131,072 页起 | 0.536 | 49.596 | 13 / 0 |
| 紧接向量最后一页，从 125,000 页起 | 0.536 | 104.927 | 13 / 31 |
| 独立块，从 131,080 页起，同紧接布局的通道、die、bank | 0.536 | 49.594 | 13 / 0 |

紧接布局把末尾 64 个向量块填成向量和列表共用的满块。X=262 为加速压力测试，满块 256 页的搬移预留 256 次感测，只余 6 次普通感测，因此这四条查询会实际触发额外维护。紧接布局共复制 11,264 页，独立块为 3,328 页。匹配通道、die、bank 后，独立块组的压力时间仍约为紧接组的一半。基本读、编程和擦除延迟分别为 2.72、20、100 µs；2 通道，每通道 2 die、2 核心链路，每 die 16 bank、3 个备用块。表中计时为设备前台请求在搜索依赖下的服务时间，末次返回后单独排空维护。固定四查询支持比较布局和重排结果，缺少估计生产吞吐或尾延迟所需的请求量、自然到达和主机开销。[紧接布局的物理计数](append-x262.json) · [通道匹配对照](lane-matched-x262.json)

## 独立核验与复算

核验器流式全扫原始百万条 fvecs，四条查询的官方前 100 距离全部匹配，且第十名分界均无并列。它从原始向量重新做粗分配和 Faiss PQ 编码，按原生 ID 重新装出全部访问过的列表页，与每次设备返回记录的 SHA-256 对比；同样核对原始向量页、分阶段发出时刻和结束时刻。[核验器](check.py) · [原数据准备与资源路径](../sift-hbf/README.md)

从仓库根目录执行，使用可导入 Faiss CPU 1.16.0 的 Python、归档 SIFT 文件与固定版本原生 HBF 模拟器。大型媒体映像与原生索引写入 build/hbf-ftl-audit/sift-ivfpq。

```bash
sift_python=/home/kexin/browsecomp-1p5b/venv/bin/python
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$sift_python" calibration/sift-hbf-ivfpq/prepare.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$sift_python" calibration/sift-hbf-ivfpq/replay.py --out /tmp/sift-hbf-ivfpq
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$sift_python" calibration/sift-hbf-ivfpq/check.py --out /tmp/sift-hbf-ivfpq
```
