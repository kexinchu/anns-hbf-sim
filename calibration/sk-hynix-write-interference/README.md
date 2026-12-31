# SK hynix 混合读写干扰与主机刷新

## 来源与可复现范围

Zhang、Min、Kim 于 2026-12-03 发表的预印本使用 SimGrid C API 和 libsimgrid。其 v2 源包提供论文、矢量图、参考文献和排版文件；包内文件清单保存在结果中。所查正文与附件未给出模拟器实现、图 5 的随机种子、测试窗及具体的 AXI ID 配置，因而无法在作者二进制上重跑。本文重建其公开参数下可独立检验的平面排队机制。[论文 §III-F、§IV-B](https://arxiv.org/html/2612.04793v2#S4.SS2) · [作者存档](https://arxiv.org/src/2612.04793v2)

本项目使用的是 Mei 等人的 HBF-EventLab，另一篇论文、另一套 C++ 事件循环。项目将其固定在 `be69dfa0d7e297e7081ad4d68b900bd9ca62dab5` 后再应用本地扩展。已有跨模型迁移校准用 EventLab 与 FlashLab 逐页读源、写目标并核对擦除；早期 paper-curves 是另一篇 ANNS 论文的只读容量及并发对照。这两套工作均不包含本次的 80 GB/s Poisson 随机读与 0.25 GB/s 顺序写组合。[EventLab 原论文](https://arxiv.org/abs/2611.19861) · [固定源码](https://github.com/sjtu-epcc/HBF-EventLab/tree/be69dfa0d7e297e7081ad4d68b900bd9ca62dab5) · [原迁移校准](../hbf-migration-cross-model/README.md) · [只读对照](../paper-curves/README.md)

## 图 5a 的独立复算

`replay.py` 从作者的 `figures/mixed_row.pdf` 提取三个分位数的折线顶点，以左图的横纵轴主网格校准。每个实验是一片 SG3 模块的 128 个独立 FIFO 平面（16 bank × 8 plane），输入 4 KiB 均匀随机页；读是 80 GB/s 开放 Poisson 到达，写按给定 GB/s 间隔逐平面轮转。读、编程独占 plane 的时间分别为 2 µs、100 µs，关闭抢占。响应从外部到达开始计算，并加上论文给出的隔离读延迟扣除感测后的 0.1814 µs。没有参数通过对图 5 拟合获得。[论文表 III、隔离读分解及混合负载](https://arxiv.org/html/2612.04793v2#S4)

8 个种子各预热 2 ms、统计随后 20 ms，共 3,124,018 次读，各档共用完全相同的读到达。表中为逐种子分位数的平均值，单位 µs。

| 写入 GB/s | 论文图 p50 | 复算 p50 | 论文图 p99 | 复算 p99 | 论文图 p99.9 | 复算 p99.9 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.202 | 2.181 | 5.981 | 5.999 | 7.965 | 8.283 |
| 0.25 | 2.206 | 2.181 | 89.779 | 88.390 | 101.616 | 101.617 |
| 0.50 | 2.212 | 2.181 | 96.310 | 95.781 | 102.917 | 102.478 |
| 1.00 | 2.272 | 2.181 | 99.284 | 99.396 | 102.917 | 103.404 |

0.25 GB/s 写流相当于输入读流的 0.3125%，但长编程占用同一 plane 的期望比例是 `(0.25e9/4096) × 100e-6 / 128 = 4.768%`。实测 4.75% 的读到达时其 plane 正在编程。p99 放大倍数在论文图中为 15.01，复算的配对种子均值为 14.73；该档 p99 八个种子的实测范围为 87.71–88.96 µs。保持写 DLU 数和到达时刻，并把写移到不与读共享的另一组 plane，八个种子的读 p50、p99、p99.9 均逐一恢复为各自只读值。

这个重建只处理 plane FIFO 冲突和常数隔离开销。每个平面在所选时间窗接收的写少于 256 次，假定窗口从块内已可编程的页开始并避开同步擦除。读采用冷、均匀、不重复命中缓存的近似；TSV、ECC、主机 ID/反压、共享链路、读挂起和擦除长尾需要单独的资源模型。图中高写入端以及作者报告的 5.1 ms 主机尾延迟没有由该重建验证。0.25 GB/s 时的 −1.55% 差异保留在结果中，现有信息不能唯一分解它。[作者曲线与全部种子](result.json)

## 当前服务中的单次受控维护

`local_maintenance.py` 运行真实的 `rolling_page_server-wordline-app`（SHA-256 `8e5d6a97…`），将 `tR/tPROG/tERASE` 设为 2/100/1000 µs。介质共有 2 个 host channel，每通道 2 die，每 die 16 bank、8 个 host frame。预先安装 4 个真实 4 KiB 页；在运行期读取同一物理块的页 0 和 1，让读扰阈值 2 恰好触发源块的一次完整迁移。对照将阈值关闭，保持所有读到达、字节、位置和介质时间一致。目标块第一页编程时，以 READY 后 1.050 ms 的绝对时刻同时提交两个新 4 KiB 请求。两者都在 host channel 0。

| 见证请求 | 无刷新时从到达到主机 PAGE 返回 | 有刷新时 | 前台发令等待 |
|---|---:|---:|---:|
| 同 die 的不同 bank，逻辑页 2 | 2.666 µs | 159.012 µs | 156.447 µs，等待映射提交 |
| 另一 die，逻辑页 32 | 2.791 µs | 2.565 µs | 0 µs |

在严格相同的到达时刻，另一 die 可以发令；同 die 中甚至不同 bank 的读也由当前主机策略延迟到映射发布。两档逐一验证完整 4 KiB 的数据及 SHA，并从 NAND 跟踪验证第一次编程确实跨越了到达时刻。这里测的是两次指定请求的响应。查询是否遇到该窗口取决于刷新触发、数据布局与到达分布。从一次受控阻塞或论文的外部顺序写比例都不能推出 IVF、图查询的 p99。[本地逐事件结果](local-result.json) · [本地控制器](../../src/rolling_page_server.cpp) · [上游 bank 资源状态](https://github.com/sjtu-epcc/HBF-EventLab/blob/be69dfa0d7e297e7081ad4d68b900bd9ca62dab5/include/hbf_eventlab/runtime/device_runtime_state.hpp)

## 复算

仅需 NumPy、Poppler 的 `pdftocairo` 和带 FTL trace 的服务程序。顺序写和独立 plane 测试使用向量化 FIFO 递推，并由独立逐请求循环检查该递推。运行以下命令会保留仓库内原有证据。

```sh
d=build/hbf-ftl-audit/sk-hynix-interference
mkdir -p "$d"
curl -fsSL https://arxiv.org/src/2612.04793v2 -o "$d/source.tar"
.venv/bin/python calibration/sk-hynix-write-interference/replay.py \
    --source "$d/source.tar" --out "$d/recheck.json"
python3 calibration/sk-hynix-write-interference/local_maintenance.py \
    --server build/hbf-ftl-audit/rolling_page_server-wordline-app --out "$d/local-recheck.json"
```
