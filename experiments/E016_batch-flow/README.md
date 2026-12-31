# E016 · 3 TB/s 接收下的 SPANN 批大小与预取

## Objective
T034–037，F170–179。在高带宽接收端隔离整批依赖与计算成本。仅改变接收端，不假定 GPU 算力也同步提高。

## Hypothesis & falsification
H018。固定整页单份和 3,000 GB/s 接收，10 ms 与 7 GiB 内，跨批预取最优 QPS 比整批串行最优提高至少 10%。H019。两组查询分次路由及去重发布在相同约束下比跨批整批发布最优再提高至少 5%。 以同工作量移除 HBF 等待的上界分解暴露等待。另列两遍及超限点，分开报告均值与尾部。

## Setup
RTX 4060 Laptop，原环境和 GPU 锁。HBF 16 通道、每通道 192 GB/s，20,000 banks 与全局 QD 20,000，20 µs 感测，4 KiB 整页。独立 3,000 GB/s 接收，落位释放信用。时间线重放，不模拟接收争用或外部 DMA 额外延迟。

## Dataset / workload
E011 相同 LAION 30M、1,024 查询、两遍 SPANN p35、单副本。冻结各遍路由和有序 Top-10，另测实际各批大小 CAGRA 路由时间并审计偏差。精排使用原始 FP16。对照原结果和真值，若有序 Top-10 不同则不可比。

## Baselines
B1/2/4/8/16/32/64，W1/2/3/4/6/8/12/16。整批串行 W1，先完成整批再发布的跨批预取 W≥2，以及拆成两半的路由增量发布 W≥1。B1 无法拆分。整批串行增加等待名额不能产生重叠。按当前在线完成的查询组发出，组间页去重。独立测实际半批路由调用，禁止按比例切分。每遍独立排空，闭环延迟从准入起含等待，未计外部组批到达。

## Methodology
GPU 路由、地址映射、发页、完成及打分串行，HBF 可与 GPU 重叠，优先打分已到齐批。每个 W>1 批额外计 10 µs 窗口控制，参考 E014。固定各批号排序，GPU 计时前预热，工作集允许缓存，供数准备和审计不计入。峰值按索引、保留的并发页槽及映射、队列、临时区核算。数据和执行脚本见各运行。阈值在 GPU 正式运行前登记。

### 归因对照
正式 GPU 采集期间、读取完整结果之前增加以下诊断。保持双路由与分组页序、仅延迟提交至两组均完成，量化真实提前间隔能节省多少等待。整批路径另外测试准入即知道地址、无等待上界和精排阶段缩短一半。所有这些都是条件重放，不参加主排序。每遍独立计时，报告合并时间与每遍结果。

### 计时和容量的边界
每次调用真实 CAGRA、头距离和主机整理得到路由耗时。在组结束后向后级提供归档 p35 的该组活跃头。计时中保留位图映射、提交和通知同步、GPU 精排及结果取回。返回槽按实际页面分配，打分校验时用本地镜像填充所需向量且冲洗缓存。镜像准备、基准核验和本机 PCIe 供数不计入理想接收时钟。前后两组分别发门铃，第二组剔除第一组的页并追加到队尾，整批只消费一次完成队列。T038 复核指出主机同步与重复扫描是本实现的一部分。两次独立路由不能代表一个原生检索核逐步输出已确认的列表。

每遍闭环同时准入 W 批，写出一批的 Top-10 后立即补一批。单条 GPU 时间线按已落位的最早发布批优先精排，否则继续路由。HBF 按批 FIFO 服务，一批内共享同一队列，上一批未落位的部分会推迟新批进入控制器。两段间隔来自实测 GPU 阶段。每批的暴露等待只累计没有可执行 GPU 工作、必须等介质的时间。消除等待上界保留全部路由与控制成本。它是本实现的上界，不能用来推断纯 GPU 内核占用率。

显存分开列出 GPU 计时夹具实测峰值与服务重放估算。由前者减去 4 GiB 统一落位区、512 MiB 本地源、120 MB 写标志和 64 MiB 缓存冲洗区，保留索引、第一份队列及工作区。每个并发槽按该批大小全轨迹的最大页数预留 4 KiB/页，每个额外槽另加 30 MB 地址映射、28 B/页的页号和 SQ/CQ、4 MiB 临时区。此估算仅适用于这些地址和负载。对新的查询，应先验证 1,048,576 页的运行缓冲上限或实现动态扩容。B128 在已核对的历史轨迹中单批最大接收区即超过 7 GiB。

## Reproduction
在仓库根目录用项目管理 CLI 的 run 子命令为 E016 注册独立 ID。保留原始文件不覆盖，正式运行顺序如下。启动脚本使用项目匹配内核 595.99.02 的兼容库和现有 GPU 独占锁，无系统驱动变更。

```sh
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E016 gpu-new
bash experiments/E016_batch-flow/code/reserve.sh gpu-new
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E016 flow-new
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/E016_batch-flow/code/flow.py flow-new gpu-new
```

原始归档依次为 [GPU 冒烟](results/smoke-001/run.json)、[时钟冒烟](results/check-001/run.json)、[正式 GPU](results/gpu-001/run.json) 和 [重放](results/flow-001/run.json)。冒烟每种大小只选前一批。冒烟后加入计时外的本地镜像预读，[旧版源文件](configs/smoke-001-bench.py) 保留。对原始正式数据可执行以下复算。完整时钟单元测试见 [T035 记录](handoff-media.md)。

```sh
.venv/bin/python experiments/E016_batch-flow/analysis/coverage.py
.venv/bin/python experiments/E016_batch-flow/analysis/tables.py
.venv/bin/python experiments/E016_batch-flow/analysis/figure.py
```

### 探索性边界加密
第一轮 B16/W2 与 B32/W2 跨越 10 ms，B32/W1 与 B64/W1 也跨越 10 ms。登记同协议探索轮，实测 B16、20、22、24、26、32、40、44、48，W1、2、3。B16/B32 是同轮锚点。每遍仍是同一组 1,024 查询，不补虚假数据，末批以真实剩余查询数参与路由和精排，均值和 P99 按查询数加权。与等比扫描分开判断，不事后修改 H018 和 H019 的原始检验。F174–175。

## Results
[等比扫描主表、各遍结果及所有超限点](analysis/grid.md) · [主图](figures/flow.png) · [GPU 分段](results/flow-001/raw/stages.csv) · [时序](results/flow-001/raw/timelines.npz)

F170。GPU 正式轮 6,080 次批观测，共 26,624 条查询路径输出，命中与有序 Top-10 全部吻合，每个配置 Recall@10 为 19,470/20,480（95.068%）。批内去重合计核对 431,747,426 个物理页号。GPU 夹具实测峰值 5.655 GiB。固定排名和现场 CAGRA 路由有 4,109/26,624 条查询的活跃头集合不同。后者实际列表记录数量的均值偏差在 −0.006% 至 +0.068% 内。[真值可见性检查](analysis/coverage.csv)给出现场路由覆盖率 95.068%–95.176%，仅为可达召回上界。

F171。等比网格有 104 个主对照和 160 个诊断配置，主对照 37 个达标，27 个仅延迟超限，40 个同时超显存和延迟。最佳整批 B32/W1 为 4,232 QPS、147.25 GB/s 有效带宽。最佳跨批 B16/W2 为 4,347 QPS、153.59 GB/s。最佳两组 B32/W1 为 4,191 QPS、145.84 GB/s。H018 为 +2.72%，H019 为 −3.58%，均没有达到登记的提升幅度。两遍按相同查询分开重选，最优配置相同。

## Analysis
F172。固定 B16，从 W1 到 W2，QPS 由 3,736 提高至 4,347，平均每批暴露等待由 612 µs 降到 0。相同 B32、W1 下，第一组提前 391 µs 发出，最后一组推迟 512 µs。对比双路由相同页序、等第二组完成再发，提前提交节省 437 µs 等待。相对单次整批路由多花 502 µs 的计算和控制成本，考虑页序变化后净慢 73 µs。额外处理包括再调用一次 CAGRA、主机回读、同步及全库位图扫描。

F173。B16/W2 在模型内精排占每批摊销时间的 70.4%，其余以路由为主。B32/W2 可达到 4,881 QPS，但平均 12.98 ms。B64/W1 单计算与控制 11.62 ms，零等待也难达标。假如准入即知整批地址，保留完整计算的等比网格最优为 B32/W1 的 4,888 QPS。若只将实测精排阶段时长减半，整批路径网格最优为 B32/W2 的 7,907 QPS、8.03 ms。这是两个反事实诊断。串行时间线含 GPU 操作和主机同步，不能据此确定 SM 饱和度。

### 加密组的复算
[加密配置](configs/border.json)将 16 和 32 两档作为同轮重复对照。末批不填充，nominal 表示目标大小，b 是每次实际调用大小。设备槽数在启动前按各单查询页数之和检查。加密组调用同一个 Bench 执行路径。重放及绘图的原始输入为 edge-001、edge-flow-001。重跑前用 CLI 注册全新 ID 并保留原运行。等比扫描复跑前可先执行容量预检。

```sh
.venv/bin/python experiments/E016_batch-flow/analysis/preflight.py
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E016 edge-new
bash experiments/E016_batch-flow/code/edge.sh edge-new
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E016 edge-flow-new
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/E016_batch-flow/code/edge_flow.py edge-flow-new edge-new
```

### 10 ms 边界的实测与重放
[边界组表格](analysis/border.md) · [边界图](figures/frontier.png) · [全部 158 条主对照](analysis/primary.csv) · [带宽分解](analysis/busy.csv) · [重放详情](results/edge-flow-001/raw/policies.csv)

F174。增补轮实测 1,400 个批次，含 28 个真实尾批。36,864 条有序输出全部一致，独立验证 588,590,052 个页号。54 个主配置有 17 个达标。B44/W1 整批达到 4,353 QPS，回传 278.08 GB/s，有效 149.80 GB/s，平均仅比目标低 20.25 µs。B20/W2 跨批预取为 4,160 QPS、146.60 GB/s。B40/W1 分组为 4,030 QPS、139.69 GB/s。B22/W2 的两遍均值分别为 10.154 和 9.927 ms，合并 10.040 ms，按规则排除。两轮相同的 B16/W2 从 4,347 变为 3,898 QPS，变化达 10.32%，其中路由均时从 0.865 增到 1.223 ms。跨轮点估计的微小差距不足以确定优劣。现场头集合有 6,997/36,864 条与冻结输入不同，另列 [现场覆盖率](analysis/edge-coverage.csv)。

F175。固定 B20，跨批预取从 3,625 提高到 4,160 QPS，暴露等待从 709 µs/批降为 0，实际介质阶段仍需 709 µs。模型给出的取页阶段带宽 1,845 GB/s，活跃时间占比 14.99%，回传向量有效率 53.03%，相乘得 146.60 GB/s。每批 4.733 ms 计算与控制中，精排占 3.185 ms。B44/W1 中取页阶段带宽 2,157 GB/s，活跃占比 12.89%，有效率 53.87%，精排占每批摊销时间约 68%。B40 分组与推迟发页的同页序对照可省 523 µs 等待，较原生整批新增 996 µs 计算与控制，计入页序差异后慢 492 µs/批。

## Conclusion
等比网格 H018、H019 均拒绝。接收带宽很高时受精排等 GPU 端执行及控制速度主导。跨批预取能把已有请求等待隐藏，但增加在途批数也会提高响应时间。加密轮最高吞吐为 B44/W1，等比轮最高有效带宽为 B16/W2。两轮的绝对吞吐差和设备计时变化无法支持某个策略全面领先。按批摊销时间不同于单条查询响应时间，尤其在 W>1 或末批未满时。全局 QD 上限不意味着任一时刻都能提交两万页。

## Verification
T035 [时钟等价性与堆测试](handoff-media.md)，T036 [独立复算](verification/review.md)。首轮 264 档全部复算，边界轮 54 条主结果独立复算。边界轮其余 81 个诊断点为自检。T036 首次归属校验漏计 111,727 个常驻头，修正审阅脚本后重算通过。GPU 未在复核中重跑。所有原始运行均退出 0。

## Next steps
在同一批次测量设备距离核、Top-10 归并、主机同步分量，把低成本原生发布与双调用分组拆分评估。真实设备还需测共享接收带宽和服务排队。复算加密轮的分析与图表可依次执行以下命令。

```sh
.venv/bin/python experiments/E016_batch-flow/analysis/edge_coverage.py
.venv/bin/python experiments/E016_batch-flow/analysis/border.py
.venv/bin/python experiments/E016_batch-flow/analysis/frontier.py
```
