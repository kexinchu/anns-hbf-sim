# 普通 NVMe 上 MaxSim 试读与直接续读的交叉对照

从 SciFact 的查询向量开始计时，实读原始文档 token，返回有序 Top‑10。一次运行只使用一种索引布局，每个原始 token 仅存一份。采用原有 16 条校准查询确定常用簇。在 96 条复核查询上，96 × 4 种布局和取数方案 × 2 种读并发 × 2 次重复，共 1,536 次执行。每次均与先前独立地址回放核对了有序文档 ID、不同页、连续段和点积数。

| 布局与查询方法 | 真 Top‑10 命中 / 960 | 1 读线程 P50 / P95（ms） | 8 读线程 P50 / P95（ms） |
|---|---:|---:|---:|
| 常用簇集中，按查询试读，再选 256 篇 | 851 | 192.27 / 216.49 | 108.26 / 117.58 |
| 常用簇集中，总读常用簇，再选 384 篇 | 852 | 141.48 / 163.29 | 97.56 / 106.39 |
| 常用簇集中，直接选 512 篇 | 865 | 153.04 / 192.58 | 95.74 / 108.46 |
| 按文档存放，直接选 512 篇 | 864 | **125.76 / 145.19** | **86.58 / 104.01** |

对每条查询先取重复运行中位数，再跨查询计算分位数。两种试读方案都先为 1,024 篇各读一个局部簇，用到达的完整 token 重新选择续读名单。直接方案按质心初始分选 512 篇，省下一次反馈和跨文档试读。四种方案均利用已到页里的完整 token，最终精验 32 篇。按文档布局的直接方案比集中常用簇、试读后续读 384 篇的方案多命中 12 项，两个并发设置下平均查询用时配对差的 95% bootstrap 区间分别为快 15.21–17.50 ms 和 9.31–11.46 ms。有限查询样本和不同候选宽度约束了这项结论。

两个文件均放在同一块 ZHITAI Ti600 1TB NVMe 的本地文件系统。目录、质心和值得尝试的簇由内存路由，实际 token 负载使用 Linux O_DIRECT、4 KiB 页、最长 128 KiB 的 pread。每个阶段只提交此时已经确定要读的数据，待所需页返回才计算点积、更新分数、决定下一阶段的请求。计入质心打分、选候选、请求构造、I/O、FP32 点积、排序及 Python 驱动；各组 BLAS 使用 2 线程。每条查询重置可见页和得分状态，各方案和读线程数随机交错。控制器缓存可跨查询存在。测试单查询服务时间，数据约 224 MiB，可以容纳在该机内存中。此设置针对显式读 SSD 的情形；未测算开放到达时的吞吐和排队。

先行的同一集中布局小实验用了预先随机选定的 24 条和 3 次重复，共 432 次。三方案各命中 217/240，单读线程下常用试读最快，8 读线程下直接读最快。加入按文档布局的完整对照后，两种读并发下最快的都变成按文档直接读。强基线应当能自行选择布局。[24 查询测量](ssd_search.json) · [96 查询逐次测量](ssd_both_layouts.json) · [分位数和配对区间](ssd_summary.json)

独立的 48 条查询用同一集中布局、续读 384 篇和精排 32 篇。全用常用簇与全用查询定制簇分别命中 443/480 和 464/480，后者多发 90.2% 的连续段。若只有 128 篇可获个性化读取，随机分配、按质心分差分配、只按续读截止排名分配分别命中 446、448、450 项。分差相对随机的 95% 区间为 −0.83 至 +1.67 个召回百分点。该组为独立地址回放。[有限个性化预算实验](mixed_pilot.py) · [逐查询结果](mixed_pilot.json)

以下命令从仓库根目录运行。沿用已有 SciFact 导出、球面 IVF 和试读布局校准结果。测得的墙钟时间随主机和负载变化。

```sh
mkdir -p build/anns-maxsim-discovery/direct-read
cc -O2 -Wall -Wextra -fopenmp -shared -fPIC calibration/anns-maxsim-discovery/ssd_fetch.c -o build/anns-maxsim-discovery/direct-read/fetch.so
export PYTHONPATH=build/anns-maxsim-discovery/python-deps
export OPENBLAS_NUM_THREADS=2
export OMP_WAIT_POLICY=PASSIVE
.venv/bin/python calibration/anns-maxsim-discovery/ssd_search.py --prepare --output calibration/anns-maxsim-discovery/ssd_search.json
.venv/bin/python calibration/anns-maxsim-discovery/ssd_search.py --compare-doc --queries 96 --reps 2 --output calibration/anns-maxsim-discovery/ssd_both_layouts.json
.venv/bin/python calibration/anns-maxsim-discovery/ssd_summary.py
.venv/bin/python calibration/anns-maxsim-discovery/mixed_pilot.py
```
