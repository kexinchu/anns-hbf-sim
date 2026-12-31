# 两条真实 CUDA 查询的 HBF 读完成时间对照

使用 LAION 1M 的第一个查询。IVF 从既有 GPU 运行取得一轮候选页，图搜索从同一查询取得 24 轮前沿。按原始 corpus 页号初始化 EventLab。每个返回页与已通过 CUDA 校验的 4 KiB 向量数据逐字节比较。模型采用两个通道、每通道两颗 die、每颗 die 十六个 bank/plane，均配置 2,720 ns 感测时间，关闭维护。

| 查询 | 请求页 | EventLab 平均页响应 | FlashLab 平均页响应 | 配对页响应差范围，FlashLab 减 EventLab |
|---|---:|---:|---:|---:|
| IVF | 256 | 3,079.677 ns | 3,132.853 ns | −367.643 至 +144.315 ns |
| 图搜索 | 1,936 | 3,095.823 ns | 3,139.131 ns | −551.682 至 +317.609 ns |

两条查询的全部请求在两个模型中都触发了物理读，没有可比较的缓存命中样本。IVF 从本轮最早发令到最后一页 HBF 完成分别用时 109,221.736 ns 和 109,024.760 ns。图搜索的 24 轮中，FlashLab 末页完成较早 8 轮、较晚 16 轮，差值介于 −196.976 和 +59.024 ns。逐页中位数差为 +59.024 ns；并发下的轮结束时间取决于最后完成的一页。

EventLab 以八个 frame 和归档的 CUDA 间隔运行。FlashLab 在一个会话中按 EventLab 的每个实际发令时刻接收同一五元组物理地址的整页请求。EventLab 在 `FG-COMPLETE` 记录返回，此后才是 HBM 中转和 frame 释放。图搜索的 23 个轮边界中，下一轮首个请求最少晚于 FlashLab 前一轮末页 38.895 µs。两端观测到的 HBF 在途峰值均为 8。这里测量的是给定本地发令时间时的 HBF 响应，外部模型的返回没有驱动下一次发令，也没有重跑 CUDA。

## 复算

脚本依赖 Python 3.11 以上、NumPy、含 `FG-ISSUE` 和 `FG-COMPLETE` 的 EventLab server、CUDA 查询归档，以及已编译的公开 FlashLab 源码。每次运行使用新的输出目录。脚本核对源代码版本、可执行文件哈希、原始物理地址、字节和请求发令时间，输出每页原始观测与逐轮汇总。[FlashLab HBFSim 固定版本](https://github.com/FlashLabAE/HBFSim/tree/8ab183cc511770649c084eb58b048aabfc60afbc)

```bash
.venv/bin/python calibration/laion-hbf-page-cross-model/replay.py \
  build/hbf-ftl-audit/laion-page-cross-model/rolling_page_server \
  build/hbf-ftl-audit/external-reference/HBFSim-8ab183cc511770649c084eb58b048aabfc60afbc \
  build/hbf-ftl-audit/laion-cuda-physical-verified \
  build/hbf-ftl-audit/laion-page-cross-model-fresh
```

[汇总与全部轮次](result.json) · [IVF 逐页配对](ivf/page-pairs.csv.gz) · [图搜索逐页配对](graph-exact/page-pairs.csv.gz)
