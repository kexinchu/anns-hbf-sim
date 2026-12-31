# 3D NAND 保持年龄、工艺字线层与迁移

此基准独立核对两篇器件实测论文和一次真实服务回放。器件测量使用 3D charge-trap NAND，HBF 服务运行验证逻辑页的数据、映射与巡检时钟。公开来源为作者 PDF 中的矢量曲线和散点，缺少每颗原始芯片的逐位采样和置信区间。[Luo 等，SIGMETRICS 2018](https://people.inf.ethz.ch/omutlu/pub/3D-NAND-flash-lifetime-early-retention-loss-and-process-variation_sigmetrics18_pomacs18-twocolumn.pdf) · [HeatWatch，HPCA 2018](https://users.ece.cmu.edu/~saugatag/papers/18hpca_heatwatch.pdf)

## 同一保持年龄可产生不同的原始误码率

| 实验 | 条件 | 从作者图形独立读出的结果 |
|---|---|---|
| SIGMETRICS 图 23b | 20°C，10,000 次 P/E；9 个数据年龄，约 429 s–24.05 天 | MSB 的 RBER 从 3.50e−5 增至 5.41e−4（15.43×），LSB 从 3.04e−5 增至 2.19e−4（7.22×） |
| SIGMETRICS 图 5b | 10,000 次 P/E，按作者归一化的上端 0 至下端 100 比较同一颗 NAND 内部工艺字线 | 主样本 MSB 的最大 RBER 位于深度 54.29，是上端的 20.78×，与正文给出的约 21× 一致。另一芯片的对应峰值在深度 65.71，为上端的 8.69× |
| SIGMETRICS 图 18b | 每个 P/E 取值均在编程后 50 分钟读取，附录 A.1.2 脚注 10 | 比较 10,000 次与 0 次 P/E，MSB RBER 是 15.90×，LSB 是 9.02× |
| HeatWatch 图 7 | 10,000 次 P/E，分别在 0°C、70°C 完成编程和读取，保持过程也处于相应温度 | 在 5 s 时，高温/低温 RBER 为 0.403；在 1000 s 时为 3.237。取两条曲线内的时刻，按绘图使用的双对数坐标插值 |

图 23b 的前两个数据点与最后两个数据点之间，按单位秒计算的平均 RBER 增量，早期/后期分别是 MSB 的 38.6× 和 LSB 的 88.7×。该图使用同一器件系列、不同保持年龄，实验选取块的前 72 页并使用适配的读参考电压。图 18b 在相同年龄下显示了 P/E 历史的影响。图 5b 使用作者归一化的字线深度，与封装中的 die 堆叠高度是两个不同坐标。三幅图的取样条件分别记录。[方法、图 5](https://people.inf.ethz.ch/omutlu/pub/3D-NAND-flash-lifetime-early-retention-loss-and-process-variation_sigmetrics18_pomacs18-twocolumn.pdf#page=6) · [图 18](https://people.inf.ethz.ch/omutlu/pub/3D-NAND-flash-lifetime-early-retention-loss-and-process-variation_sigmetrics18_pomacs18-twocolumn.pdf#page=22) · [图 23](https://people.inf.ethz.ch/omutlu/pub/3D-NAND-flash-lifetime-early-retention-loss-and-process-variation_sigmetrics18_pomacs18-twocolumn.pdf#page=25)

HeatWatch 的温度反转给出了单个 Arrhenius 年龄的可证伪边界。若正激活能令高温更快累加年龄，且所有温度共用一条随年龄单调增加的 RBER 曲线，在相同经过时间将总是预测高温 RBER 更高。它无法同时表示图 7 的两个实测次序。作者区分编程初态和随时间增长的保持误差。§3.2 另测得相同保持时间下，过去擦写循环的 dwell time 可以影响后续保持误差。本文的对照保留了 HeatWatch 同温编程与读取这一实验条件，本实验无法分离编程温度和读取温度各自的系数。[HeatWatch 图 3 与 §3.2](https://users.ece.cmu.edu/~saugatag/papers/18hpca_heatwatch.pdf#page=5) · [图 7 与 §3.3](https://users.ece.cmu.edu/~saugatag/papers/18hpca_heatwatch.pdf#page=7)

## 表 2 对 10k P/E 样本的检验

将 SIGMETRICS 表 2 拟合式取自然对数、时间单位取秒，代入 10,000 次 P/E。与图 23b 的九个实测散点对照如下。表 2 在多组 P/E 上回归，散点来自单个选定 P/E 的一个块；两者之间的差异不能单独证明排版错误。[表 2](https://people.inf.ethz.ch/omutlu/pub/3D-NAND-flash-lifetime-early-retention-loss-and-process-variation_sigmetrics18_pomacs18-twocolumn.pdf#page=12)

| 页类型 | 图上九点的 log–log 斜率 | 表 2 按原页类型代入的斜率 | 表 2 同标签九点平均绝对相对误差 | 仅诊断，交叉使用另一标签的误差 |
|---|---:|---:|---:|---:|
| MSB | 0.3196 | 0.2149 | 45.09% | 8.67% |
| LSB | 0.2283 | 0.3292 | 73.62% | 13.83% |

图 23b 的斜率排序与作者附录文字一致，但与表 2 的标签排序相反。用同一图序号 0、2、4、6、8 五点拟合截距与斜率，再预测其余四个内部年龄，平均绝对相对误差分别为 7.65%、3.15%。这是单图内插检验。没有跨器件留出，也没有 429 s 之前的图 23b 数据。基准保留原始表标签；运行时巡检及注错策略没有据此修改。

## 真实迁移回放与接入边界

在固定服务 `8e5d6a97…` 运行两个完整的 4 KiB 页面，共用一个初始参考年龄，参考温度 20°C，阈值设为一日，关闭感测次数触发。逐次检查的数据经历两次保持迁移，映射物理块 0 → 32 → 0。每次重读 8192 字节的 SHA-256 相同。WEAR 总擦除数 1 → 2 → 3，物理块复用后的最大擦除数为 2。这里的单日阈值是测试输入。

首轮目标块第 0、1 页分别在相对 READY 的 86400000120665365、86400000141316615 ps 完成编程，发布发生在 86400000141316965 ps。下一次巡检在上一轮第一页编程后整一日触发。若以映射发布时刻当作块内最老页的编程时刻，巡检会推迟 20.6516 µs。数据在第一次成功目标编程后逐页获得新的保持起点；迁移过程中的源块仍含旧数据。恢复重放时应使用最终成功的物理目的地，P/E 历史则属于被使用的物理块。[回放逐操作坐标与时刻](migration-result.json)

可将基准并入回归，保留两条独立判据。巡检调度对比模拟器的有效年龄和新块编程事件。若要预测器件 RBER，需另取产品对物理页/字线的映射、目的块 P/E、编程温度、历史温度与前次循环 dwell，按同条件测量。读操作及地址重映射本身不会重写数据。把这些论文的室温年龄曲线直接乘以归一化层倍率，会假设尚未测量的层、年龄和 P/E 可分离；原始误码率到重读次数、CECC 或纠错后 UBER 还需要实际 ECC 与读参考策略。[保持时钟](../../src/hbf_retention_calendar.hpp) · [逐图数值](result.json)

## 复算

从仓库根目录运行。使用 Python 3.10+ 与 Poppler 的 `pdftocairo`。程序检查两份 PDF 的 SHA-256，取内嵌图的轴主刻度作标定，读取线顶点及实测圆标记中心，排除图例与拟合线。结果中的更多有效位便于复算，反映的是图形分辨率。原始实验的统计误差并未刊出。

```sh
base=build/hbf-ftl-audit/retention-device
mkdir -p "$base"
curl -fsSL https://people.inf.ethz.ch/omutlu/pub/3D-NAND-flash-lifetime-early-retention-loss-and-process-variation_sigmetrics18_pomacs18-twocolumn.pdf -o "$base/sigmetrics.pdf"
curl -fsSL https://users.ece.cmu.edu/~saugatag/papers/18hpca_heatwatch.pdf -o "$base/heatwatch.pdf"
python3 calibration/3d-nand-retention-device/audit.py "$base/sigmetrics.pdf" \
    --heatwatch "$base/heatwatch.pdf" --out "$base/recheck.json"
python3 calibration/3d-nand-retention-device/migration.py \
    --server build/hbf-ftl-audit/rolling_page_server-wordline-app --out "$base/recheck-migration.json"
```
