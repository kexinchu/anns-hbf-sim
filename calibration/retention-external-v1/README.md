# 保持年龄时钟与公开 NAND 数据对照

2026-12-12。单页 rolling server 的首次巡检时刻可以复现公开的温度加速换算。同一批真实 NAND 的物理数据表明，即使选择了相同的名义年龄，温度历史仍能改变原始误码率。下列结果度量巡检时钟及该推断的物理边界。

## 时钟实测

每种温度启动一个独立进程，将已编程块固定在该温度，读取第一个 `RET-DUE` 的事件时间。读取次数触发关闭，巡检提前量为零。每次运行的观察窗均为 160 个模拟小时。介质参数固定为 4 µs 读取、75 µs 编程及 2 ms 擦除。

- JESD218A 表 C.1 的企业 SSD 在 55°C 工作、40°C 断电时额定保持 13 周。固定此锚点和 1.10 eV，断电温度为 25、30、35、40、45、50、55°C 时，服务分别给出 101.064、49.879、25.188、13、6.851、3.682、2.017 周。六个非锚点四舍五入后均等于表中的整周。为适配服务的 ps 时间范围，将每个表中周等比缩短为一个模拟小时，检验的是无量纲温度加速比。该表适用于额定擦写寿命终点的 SSD。[SNIA 授权转载的 JEDEC 原表，第 30 页](https://www.snia.org/sites/default/files/MartyCzekalski_What_You_Should_Know_About__SSS_SV_2014.pdf#page=30)
- HotStorage 2021 的烘烤方案给出了相当于 25°C 一年的一组实验时长。以 80°C 的 11.16 h 为锚点，在绝对模拟时钟上复算另两点。设 1.10 eV，60、100°C 分别为 97.738、1.608 h，对原表 97.65、1.61 h 的相对差为 +0.090%、−0.124%。只将激活能换为 HeatWatch 从其器件组拟合的 1.04 eV，两个结果变为 86.828、1.787 h，分别相差 −11.08%、+11.01%。原表还有 120°C，OCP 产品工作温区及服务输入上界为 105°C。[HotStorage 第 5 页](https://www.hotstorage.org/2021/2021-slides/How_the_Common-SLIDES-LIQiao.pdf#page=5) · [HeatWatch §5](https://users.ece.cmu.edu/~saugatag/papers/18hpca_heatwatch.pdf) · [OCP §9.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=106)

## 硅片误码率

HotStorage 作者在真实 3D NAND 上比较了一年室温保持与等效时长烘烤。读取作者图中 3,000 次 P/E 下 25°C 一年和 80°C 约 11.16 h 的柱高，得到以下估算。±2 px 表示每根柱高各自变化 2 像素时的敏感性，器件间统计方差需要原始样本。[HotStorage 作者图，第 9 页](https://www.hotstorage.org/2021/2021-slides/How_the_Common-SLIDES-LIQiao.pdf#page=9) · [论文](https://doi.org/10.1145/3465332.3470877)

| 器件 | 25°C 一年 RBER | 80°C 烘烤 RBER | 室温/烘烤 | ±2 px 对比值的影响 |
|---|---:|---:|---:|---:|
| Charge trap | 约 0.00222 | 约 0.000747 | 2.97× | 2.84–3.10× |
| Floating gate | 约 0.000481 | 约 0.000115 | 4.20× | 3.95–4.46× |

该差异说明匹配巡检时刻无法给出真实误码率。论文测试的是 NAND 原始误码，OCP 表 33 单独列出 HBF 上电 85°C 保持 24 h 及纠错后 UBER 指标；做物理对标还需实际产品在相同 P/E、温度历史及纠错策略下的测量。[OCP 表 33](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=106)

## 可取得的 HBF 参照

Sandisk 2026 年发布的季度材料列出首颗 HBF die 已完成流片，并表示首批 HBF 产品仍计划在下一日历年送样。本次查核的公开资料中未找到产品固件、原始 HBF 页时延分布或 HBF 分层实测温升与 FTL 刷新轨迹。[Sandisk 投资者材料，第 5 页](https://investor.sandisk.com/static-files/4ca97b6e-7da4-4d52-b4ac-0e80f462716f#page=5)

SlugLab 公开了 MQSim、Dell CD8P 软件路径校准以及其 EQ3 热拓扑假设；论文将 3D-ICE 作为完整热模型参照。FlashLab 的 HBF 层级是一堆栈一个热节点，其共享封装网络连接 GPU/HBM/HBF 节点，源码还公开了模拟的 host mapping、GC 和分配机制。这些公开参照分别可验证建模与软件逻辑。[SlugLab 固定版本](https://github.com/SlugLab/HBFSim/tree/696cc8418e2d2375cdfd249ca5833dfd97e1e0f2) · [SlugLab 论文](https://arxiv.org/abs/2609.09800) · [FlashLab 热参数](https://github.com/FlashLabAE/HBFSim/blob/e008f5282e80100efebebf56c151fc35711e01be/docs/reference/thermal-parameters.md) · [FlashLab 封装代码](https://github.com/FlashLabAE/HBFSim/blob/e008f5282e80100efebebf56c151fc35711e01be/src/physical/package_thermal.cpp) · [FlashLab 主机管理](https://github.com/FlashLabAE/HBFSim/blob/e008f5282e80100efebebf56c151fc35711e01be/docs/reference/host-hbf-management.md)

## 复算

从仓库根目录运行。脚本只需 Python 标准库、`pdftoppm` 及支持保持巡检的服务二进制。`result.json` 保存每次首次巡检的原始 ps 和柱高，PDF 固定 SHA-256 保存在脚本与结果中。

```sh
curl -fsSL https://www.hotstorage.org/2021/2021-slides/How_the_Common-SLIDES-LIQiao.pdf -o /tmp/hotstorage21-retention.pdf
cmake -S . -B build/retention-external -DCMAKE_BUILD_TYPE=Release
cmake --build build/retention-external --target rolling_page_server -j4
python3 calibration/retention-external-v1/replay.py build/retention-external/rolling_page_server /tmp/hotstorage21-retention.pdf build/retention-external/result.json
```
