# T205 · SPANN 和 RUMMY-style 的单批轨迹

[导出代码](../code/lists_light.py) · [运行记录](../results/lists-002/run.json) · [输入摘要](../results/lists-002/raw/inputs.json) · [逐点核对](../results/lists-002/raw/console.log)

lists-002 完成 31 个配置。各列总量是跨配置累计的逻辑请求，不能当成一次查询的开销。

| 方法 | 不同召回点数 | 召回范围 | 至少 95% 的点数 | 总读取轮数 | 总逻辑页数 |
|---|---:|---:|---:|---:|---:|
| SPANN | 23 | 84.71%–97.89% | 11 | 5,888 | 238,849,070 |
| RUMMY-style | 8 | 82.59%–97.29% | 4 | 68,680 | 545,785,877 |

[E050 同形状参照](../../E050_serial-sharing/analysis/grid.csv)中，SPANN 35 为 4,940.87 QPS，RUMMY-style 300 为 2,361.17 QPS。统一重放可用这两个值复核计时边界。两者都在本机标定后投影到 H200 和 SG3。

## 召回和读取

采用 LAION 30M 的前 1,024 个有资格查询和精确 Top-10 第 256–1279 行。逐条核对归档头列表与真值的对应关系。每档只用 E046 的 r0，保留同一批四个查询之间的列表共享。按列表编号升序重建逻辑页范围，核对所有轮次的批号、累计页数及总召回。两个锚点额外核对 E050 B4 L1 的逐段起点和长度、逐轮评分数、每个查询的命中数、答案摘要、有效字节、私有空间及应用计时。SQ/CQ 和 SG3 由统一重放另计。

- SPANN 每批一轮。复制列表每条记录含四字节 ID 和 1,024 字节向量。18 档来自 [staged 原始记录](../../E046_motivation-sg3/results/spann-001/run.json)，以精确答案交集和真值所在头、复制列表归属两种算法逐 ID 交叉核验。15、19、20、27、68 这五档采用 [E046 补充路由](../../E046_motivation-sg3/results/spann-supp-001/run.json)，根据实际路由与复制目录重新算出每个真值是否可达，核对归档的 gt_hits，再用独立保存的 GPU 返回答案验证全部命中位置。
- RUMMY-style 每页四条向量，每轮最多 8,192 页，不拆分列表。80、160、320、480 使用 [E046 首次保存的列表](../../E046_motivation-sg3/results/ivf-001/run.json)，保留边界修正。200、260、300、365 使用 [原始路由](../../E046_motivation-sg3/results/rummyroute-001/run.json) 和 [实际答案](../../E046_motivation-sg3/results/actual-rummy-002/run.json)。每档用所有答案和真值逐 ID 求交，并核对真值所在列表是否被探测。只复用旧轨迹的决策和页布局。

## H200 应用时间模型

沿用 [E047 的分段标定](../../E047_h200-comparison/code/list_common.py) 和 [E050 单接收区串行计时](../../E050_serial-sharing/analysis/lists.md)。SPANN 35 和 RUMMY-style 300 逐轮复用 E050 数组。其余点为应用模型估算，均未测量真实 H200 或 HBF。距离计算保留每次评分至少 1,040 字节除以 4.8 TB/s 的时间下限。

SPANN 固定路由、目录和每查询归并时间。把 35 头对应批次的距离时间按实际评分对数缩放，列表归并按活动列表数及 E047 并行度系数缩放。未单独建模目录、路由排序随头数的变化。

RUMMY-style 对照 E047 的 300 探测 B1 与 B4，用每批平均不同列表数估算主机规划和最终归并的固定部分。保持 B4 对应批的固定部分与 GPU 路由开销，用实际不同列表数缩放其余部分。按 B4 同批标定得到每次距离评分的费用和每组剩余费用，再按实际评分次数和分组计价。最后一组归并一次。跨批宽估计固定部分同时受查询数影响，小组的扫描时间也可能偏离均值。该估计适用于本仓库适配器。

## 复核

[完整核页程序](../code/lists.py) 在 [lists-001](../results/lists-001/run.json) 逐页核对了全部 784,634,947 个逻辑页，与 E046 归档顺序一致。磁盘排队期间安排的 lists-002 直接核对分组和轮次，读取 E046 原运行清单中的轨迹摘要。两次运行的 31 份 NPZ、inputs.json 和 console.log 的 SHA-256 逐项相同。两条路径各占一个单线程 CPU 锁。导出程序不触发 GPU、SG3 或新的性能计时。复现时从仓库根目录运行，替换为未用编号。

```bash
.venv/bin/python experiments/E055_recall-h200/code/record.py lists-002 check .venv/bin/python experiments/E055_recall-h200/code/lists_light.py
.venv/bin/python experiments/E055_recall-h200/code/record.py lists-001 lists .venv/bin/python experiments/E055_recall-h200/code/lists.py
```

## 五档 SPANN 逐 ID 补验

[lists-003](../results/lists-003/run.json) 用[复核程序](../code/lists_answers.py)从 [E046 的 GPU 评分归档](../../E046_motivation-sg3/results/actual-001/run.json)依序读取 256 批返回的 Top-10，核对原始文件和 r0 路由摘要。共 5,120 次查询、51,200 个返回 ID，每条查询均有十个不同的有效 ID。重新与精确 Top-10 求交，全部真值位置与 gt_hits 相同，逐查询命中数与 lists-002 相同。按 15、19、20、27、68 的顺序，命中总数依次为 9,273、9,439、9,479、9,633、9,969，每档分母 10,240。已保存[有序答案和逐查询命中数](../results/lists-003/raw/verified_answers.npz)及[对应 SHA-256](../results/lists-003/raw/verification.json)。原轨迹中的 gt_membership 记录首次导出时的依据，补验未改动原始文件、召回值或计时。

```bash
.venv/bin/python experiments/E055_recall-h200/code/record.py lists-003 lists .venv/bin/python experiments/E055_recall-h200/code/lists_answers.py
```
