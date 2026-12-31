# HBF 封装堆叠与单颗 NAND 的字线层

OCP v0.7 把 8-Hi 的高度明确定义为 Die 0 到 Die 7。§4.6 描述连续的通道本地逻辑地址、可知的 bank/die 位及 Base die 负责的映射。§11.5.2.2 指明重写从页 0、字线 0、串 0 开始，§11.5.2.6–7 要求块内按页顺序编程、失败恢复从头重写。这些规则确定了起点和顺序。我们在公开规范中没有找到将其余 4 KiB 页一一对应到工艺字线层、串和单元位页的公式。[OCP 地址映射，第 22–23 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=22) · [封装高度示例，第 29 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=29) · [块内写入与恢复，第 121–122 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=121)

实际 NAND 芯片的公开表征显示，包内温度相同，单颗芯片内的不同位置仍可能有不同的读出统计量。

| 独立实测 | 可辨识的物理变量 | 观察 |
|---|---|---|
| Luo 等，2018，3D NAND | 同一 die 内的垂直单元层、写入后的时间 | 所测器件中，中间层的原始位错误率可达顶层的 6 倍；写后约 3 小时，保留错误率已升高一个数量级。[§§4.2–4.3](https://ghose.cs.illinois.edu/papers/18sigmetrics_3dflash.pdf#page=8) |
| Chun 等，2025，160 颗三星 3D TLC、19,200 个块 | 目标读字线与受害字线的相邻关系 | 相邻字线读引起的扰动平均为非相邻字线读的 8.4 倍。作者按字线分组、P/E 周期和实测阈值建模。[器件表征及图 2–5](https://arxiv.org/pdf/2501.02517#page=2) |

这两项观察衡量的是位错误率、扰动应力及其分布。将 6 或 8.4 直接乘到时延、巡检期限或 HBF 产品的重试概率上都缺少实测依据。

## 在当前模拟器上能分辨什么

原生服务读入同一个 16 页已编程前缀。两组各读 6 个不同页，分别为模拟器物理页偏移 0–5 或 8–13，用 MAP 和 NAND 感测事件核实它们属于同一 channel、die、bank、block。没有给这些偏移指定物理字线或邻接关系。为固定温度和维护历史，每组从全新的服务开始。保留实验设参考温度 40 °C、期限 5 小时，在年龄 0 或 3 小时读。独立的读扰实验关闭保留计时，设 6 次感测触发一次搬移。每组都用独立的页特异性载荷完成整页比对，并查询读恢复计数。[复算脚本](check.py) · [六组原始回报](result.json)

| 配置 | 两种偏移序列的读耗时，µs | 原生维护结果 |
|---|---|---|
| 保留，年龄 0 | 第一页 3.299565，其余各 3.285000 | 5 小时时首次触发，一次搬移 |
| 保留，年龄 3 小时 | 完全相同 | 同一时刻触发，一次搬移 |
| 读扰，6 次感测 | 完全相同 | 两组均在 19.724565 µs 开始搬移 |

六组的读恢复计数均为零。每次迁移均读、写 16 页并擦除 1 块。HbfRetentionCalendar 以 die 的温度积分有效年龄，按 block 登记期限。前台读扰触发消耗整块的计数。模拟器可以区分某个已知页发生故障后要多花几次读重试，但需要输入触发位置；它没有量化单元层间的原始位错误率或邻接字线应力。在相同块读数的条件下，仅凭现有输入也无法识别某次查询命中了高风险工艺层。若要据此解释 ANNS 查询的尾延迟，仍需产品或校准器件的地址映射，以及从工艺位置、写入年龄、磨损到纠错/重试的测量。[保留日历](../../src/hbf_retention_calendar.hpp) · [块级读扰与首个编程时间](../../src/rolling_page_server.cpp#L479) · [封装 die 热模型](../../src/hbf_stack_thermal.hpp#L12)

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/hbf-wordline-resolution/check.py \
  --server build/hbf-ftl-audit/rolling_page_server-read-fault-pin --out /tmp/hbf-wordline-control.json
```
