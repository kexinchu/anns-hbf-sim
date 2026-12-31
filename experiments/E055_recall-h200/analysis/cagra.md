# T203 · CAGRA 风格的精确距离图搜索

在 LAION 30M 的全局 ACE 图上，按[预设搜索参数](../configs/cagra.md)生成一条覆盖 1,024 个请求的完整轨迹。[初定 14 档](../results/cagra-003/raw/sweep.csv)中，首次达到 95% 的是 48 步，9,813/10,240 命中，投影为 2,056.96 QPS。查看初步结果后，协调者从同一轨迹[加取 18 档](../results/dense-001/raw/sweep.csv)。合并后的 32 档中，[42 步](../results/clock-c2-001/raw/cagra_i042.meta.json)是达到 95% 的最快已测档，9,743/10,240 命中，投影为 2,329.14 QPS。40 步仅 9,723 次命中，比门槛少 5 个。41 步未纳入对照。

下表列出 14 个初定档位，页数和命中数均为 256 批总计。[统一时钟输出](../results/clock-c1-001/raw/console.log)结合了真实搜索决策、应用微基准和 SG3 模拟。QPS 仅适用于本仓库 B4/W1、无流水的移植方案，不能代表原生 cuVS 或实机 H200 吞吐。

| 迭代上限 | Top-10 命中数 | Recall@10 | 4 KiB 页数 | 投影 QPS |
|---:|---:|---:|---:|---:|
| 2 | 56 | 0.547% | 389,876 | 31,695.98 |
| 4 | 1,329 | 12.979% | 636,870 | 19,048.61 |
| 6 | 4,205 | 41.064% | 865,487 | 13,637.62 |
| 8 | 6,280 | 61.328% | 1,075,911 | 10,635.75 |
| 10 | 7,420 | 72.461% | 1,274,033 | 8,726.52 |
| 12 | 8,088 | 78.984% | 1,463,430 | 7,408.66 |
| 16 | 8,759 | 85.537% | 1,825,910 | 5,701.27 |
| 20 | 9,145 | 89.307% | 2,172,015 | 4,642.33 |
| 24 | 9,343 | 91.240% | 2,505,343 | 3,922.33 |
| 32 | 9,574 | 93.496% | 3,143,200 | 3,001.23 |
| 48 | 9,813 | 95.830% | 4,332,515 | 2,056.96 |
| 64 | 9,913 | 96.807% | 5,434,743 | 1,573.86 |
| 96 | 10,011 | 97.764% | 7,471,274 | 1,080.58 |
| 128 | 10,068 | 98.320% | 9,331,724 | 828.28 |

## 输入、遍历和召回

[构图代码](../../laion-ivf-rabitq/tier-frontier/graph30/ace.py)使用 cuVS 26.06 ACE 的磁盘构图模式，192 个分区，出度 64，中间出度 96，ef_construction 120。直接读取 `build/tier30/graph/ace/cagra_graph.npy`，保留原始顶点编号与邻接顺序。未采用 [BANG 页镜像](../../laion-ivf-rabitq/tier-frontier/graph30/README.md)的连通性修复、单一入口或 PQ 导航。逐行验证 `dataset_mapping.npy` 为完整排列，按图顶点映射回原始语料行。

[搜索代码](../code/cagra_search.cpp)对第 i 个请求用 `mt19937(0x128394 xor i)` 产生 128 个不重复起点。每步扩展候选池内最近的两个尚未展开的顶点，按父节点和邻接表顺序取首次出现的邻居。每个顶点每条查询最多评分一次。保留最近的 256 个候选，逐轮记录有序 Top-10 与平方距离。数据库 FP16 转 FP32 后与 512 维 FP32 查询相减，平方后用 8 个 FP32 分量累加，再按分量顺序求和，关闭乘加融合。距离完全相同时按原语料 ID 升序排列。真实答案只用于离线核对。

[30M 数据构造](../../laion-ivf-rabitq/scale256/build30.py)通过[真值生成程序](../../laion-ivf-rabitq/scale/prepare.py)穷举 FP32 距离候选、对前 32 条按 FP64 直接距离与原 ID 重排。使用 `build/laion-ivf/graph-v1/query.npy[:1024]`，与图实验的 `test.queries` 载荷逐字节一致。保留原序及重复请求，零基第 471、952 条向量相同。真值取 `build/laion-ivf/scale/data/30m.gt.npy[256:1280]`，跳过校准集。各查询的十个返回 ID 与真值集合求交，合计除以 10,240。近似同分不豁免，未用阈值补分。

## 取页和计费

[轨迹导出](../code/cagra_trace.py)依次组装 256 个连续四查询批次，批内跨轮共享页，批间清空。先取初始向量，此后每步先取邻接，再根据访问记录取新向量。按 ACE 图顶点 v 的逻辑顺序，向量页为 `v // 4`，邻接页为 `7500000 + v // 16`。两个文件都从页边界开始，省去离线 NumPy 头。首个请求决定页的轮次及顺序。32 档均无全缓存命中轮，每批读轮数为 1 + 2 × 迭代上限。42 步共 21,760 轮，读取 3,897,312 页，其中 85,767 页是邻接。

每档 NPZ 的 `by_query[256, 1+2×迭代上限, 4]` 保存逐查询展开父节点数或新评分数。零和偶数下标为评分，奇数为展开。每轮的 `vectors` 与 `parents` 是批内合计，`max_vectors` 与 `max_parents` 为四条查询的最大值。页面号见 `pages`，轮次分界见 `cuts`。每条查询的原 ID、距离、命中数分别见 `answers`、`squared_l2`、`hits`。

HBM 模型保留 120,000,000 字节排列、四条查询各两份每顶点一字节标志、9,375,000 项四字节页面目录、该档最大批次全部去重页、64 MiB 工作区以及每轮峰值页数 × 32 字节 SQ/CQ。[128 步峰值](../results/clock-c1-001/raw/cagra_i128.meta.json)计 668,933,728 字节。这里核验模型预算，未实测完整 CUDA 服务内存。

CPU 只用于生成决策和核对。主机文件读取、预读和运行耗时不计入 GPU 或 HBF 时钟。[应用计价](../code/price_graph.py)采用[本机合成输入 CUDA 微基准](../code/charge.cu)，按批内最大评分数向上取整到 8 的倍数，计入初始化、规划、距离、候选合并与[结束处理](../code/finish.cu)。没有用这些合成核生成搜索答案。数据相关的哈希冲突、缓存和归并耗时可能偏离真实实现。[统一重放](../code/replay.py)另计 SQ/CQ 与 SG3，按顺序串行相加。[补充档输出](../results/clock-c2-001/raw/console.log)中 42 步应用约 298.99 ms，SQ/CQ 合计 50.29 ms，设备 90.36 ms，1,024 个请求用时 439.65 ms。

## 中断、复核和复现

- [cagra-001](../results/cagra-001/run.json) 直接读取 ACE 重排向量。遇到磁盘争用，在第 29 步输出后用 Ctrl+C 中止。130 是会话退出码。中断后补齐失败清单、结束记录时间和原始文件摘要，保留[中断前清单](../results/cagra-001/interrupted.json)。部分数据只用于一致性核对。
- [cagra-002](../results/cagra-002/run.json) 用[另一块盘的语料副本](../code/cagra_recover.py)从头运行。先核对 1,024 个起点的 FP16 内容。再对起点至第 24 步的全部访问和答案逐字节比对，[两份前缀](../results/cagra-002/raw/prefix.json)分别为 10,319,956 和 2,048,000 字节。恢复版只改变主机向量文件、头偏移和行映射，HBF 页布局保持 ACE 顺序。
- [cagra-003](../results/cagra-003/raw/checks.json) 与 [dense-001](../results/dense-001/raw/checks.json) 从同一完整轨迹生成两组前缀。另抽 1,024 个顶点核验排列与向量，重算 143,360 + 184,320 个返回距离，逐位一致。对第 0、512、1023 条查询，重新读取图邻接、向量，逐步核实父节点选择、首次访问、候选更新和全部 129 组答案。
- [cagra-004](../results/cagra-004/raw/verified.json) 对另一块盘上 30,720,000,000 字节的文件做全量 SHA-256，与 [E025 的原始语料摘要](../../E025_shared-page/results/index-001/run.json)一致。[补验程序](../code/cagra_audit.py)用集合交集复算 32 档的每条查询命中，核验每档均为 128 步逐批页序列的真实前缀、批内无重复页、页类型与阶段相符，核对逐轮总数及最大值。

在仓库根目录运行以下命令，每次使用新编号。恢复脚本读取保存的 cagra-001 前缀，导出读取 cagra-002，补验读取 cagra-003 和 dense-001。各命令可独立核对现有归档。若从头生成全新依赖链，需同步更改这些输入编号。图搜索用本地 C++17、AVX2 和 F16C，另需现有输入文件与 NumPy。先前应用计价的数组维度错误保留在 [app-primary-001](../results/app-primary-001/raw/console.log) 和 [app-extra-001](../results/app-extra-001/raw/console.log)。统一重放读取修正后的 [app-primary-002](../results/app-primary-002/run.json) 与 [app-extra-002](../results/app-extra-002/run.json)。

```bash
E=experiments/E055_recall-h200
.venv/bin/python -B "$E/code/record.py" cagra-repeat1 cpu .venv/bin/python -B "$E/code/cagra_recover.py"
.venv/bin/python -B "$E/code/record.py" cagra-repeat2 cagra .venv/bin/python -B "$E/code/cagra_trace.py"
.venv/bin/python -B "$E/code/record.py" cagra-repeat3 cagra .venv/bin/python -B "$E/code/cagra_audit.py"
```
