# C5 开发验证与盲测结果（2026-12-03）

**新GPU实验已经完成，但机制校准尚未通过。物理在途容量未知；HBM/HBF性能结论继续关闭。**

GPU1（RTX A6000，UUID `GPU-474505f8-4b3d-0ba7-65de-8014425baee0`）确认无计算进程、显存约103 MiB后启动。GPU0的TierAgentMem PID1257790始终保留。配置前后检查仅允许探针自身进程；结束后GPU1没有计算进程。这些检查是离散快照，不是系统级独占租约。

## 冻结与验证

沿用 `calibration/c5-blind-v1/protocol.json`（SHA256 `7e9b519d34c3247dac30233a0ca704f959dd5e9bcf2345f40c993c379d6ebcd9`），没有更改访问参数、门槛或C3/C4服务系数。

开发集236配置，记录版2,124次测量、25,128,576项标量结果比较；盲测354配置、3,186次测量、37,692,864项标量结果比较，全部通过。独立CPU oracle利用permutation的逆位置直接计算第256步终点，不复用GPU逐次pointer load算法；noise结果用算术计数检查。配置集合、SM身份、时间区间、无spill也通过；5种归档损坏mutation均被拒绝。

原开发集完成后发现记录器未归档校验摘要，故仅增加每次实际结果/期望结果SHA256，并重新运行完整开发集。内核、cubin、访问协议不变；原记录保留。随后冻结 `blind-lock.json` 中的源码、cubin/SASS清单、资源模型和预测，再运行盲测，没有依据盲测调整任何参数。

数据损坏负例退出1，原因是target checksum失败；原开发集完整memcheck退出0、0 errors（与盲测使用相同cubin；记录器新增摘要发生于该memcheck之后）。新版本记录器的CPU测试通过；没有把编译或CPU测试冒充GPU验证。

## 1. 物理在途上限：无法辨识

8 warp、8MiB工作集、cg路径，三个盲测seed的中位数：

| 独立链/线程 | 第一pass时间 µs | 摊销 ns/逻辑warp load |
|---:|---:|---:|
| 1 | 38.912 | 19.00 |
| 2 | 39.936 | 9.75 |
| 4 | 43.008 | 5.25 |
| 8 | 53.248 | 3.25 |
| 16 | 82.944 | 2.53125 |

增加独立链改善摊销吞吐，但总pass时间也增长。逻辑load数量不等于同时在途的物理sector数量；可能包含cache命中、sector合并、编译器issue间隔和占用率影响。本轮没有采集已发射物理事务的计数器。**不能从这些曲线推出MSHR或请求槽数量，输出保持null。**

![完整ILP曲线](../gpu/evidence/resident-c5-validation-20261203/resident-c5-blind/ilp-curves.png)

## 2. 多CTA：确认争用，也确认排队边界

cg路径，三seed中位数；时间为每CTA第一pass的中位数，非整个grid总时延：

| 动态shared/CTA | grid CTAs | 实际同SM最大重叠CTA | 每CTA第一pass µs | whole-kernel event µs |
|---:|---:|---:|---:|---:|
| 0 | 84 | 1 | 91.136 | 224.928 |
| 0 | 168 | 2 | 113.664 | 267.008 |
| 0 | 336 | 4 | 217.088 | 473.632 |
| 32768 B | 336 | 3 | 155.648 | 533.472 |
| 66048 B | 84 | 1 | 91.136 | 229.056 |
| 66048 B | 168 | 1 | 92.160 | 425.824 |
| 66048 B | 336 | 1 | 91.136 | 792.032 |

每CTA SM ID及globaltimer窗口证实重叠，不靠grid大小猜测。66048 B配置中，单CTA时间接近稳定而整个kernel增长，符合分批驻留/排队；0 B配置出现同SM重叠，单CTA耗时显著增加。冻结的shared residency上界（66048 B≤1、32768 B≤3）全部满足。

仍不能将增长唯一归因于某级内存：grid扩大同时扩大总工作集、共享L2压力与SM内执行争用。现有C5资源子模型没有这些资源的经验证服务/issue时间，**不能直接用单CTA时延乘CTA数或添加拟合倍数来“通过”**。

![完整CTA曲线](../gpu/evidence/resident-c5-validation-20261203/resident-c5-blind/cta-curves.png)

## 3. 缓存干扰：当前探针不能充分辨识初次失效

目标工作集16KiB，第二pass含256轮访问：ca在0、16KiB、64KiB、256KiB、8MiB noise下的三seed中位数均10.240 µs；cg分别41.984、40.960、40.960、40.960、47.104 µs。

这不能证明noise没有逐出目标，也不能证明LRU或cache容量正确：目标仅128节点、遍历256步，pass内部再次重用会摊薄初次miss；globaltimer区间还有约1024 ns的离散刻度。总event包含noise读取和host发射间隙，随noise增长不能直接当作目标miss增加。

ca/cg差异是可观察的路径差异；具体命中率、逐出边界和首个reload成本仍未知。后续需要新的协议版本，把首轮逐cache-line重读与后续热循环分开，并记录更细粒度时钟；不得追改本次盲测或将它重新标成未见数据。

另一个正确性边界：n=128且步数256时整环终点回到起点，终点校验无法验证所有中间访问顺序。大工作集的独立终点oracle和负例提供额外检查，但不能宣称逐load地址轨迹已经验证。

![完整干扰曲线](../gpu/evidence/resident-c5-validation-20261203/resident-c5-blind/interference-curves.png)

## 同图同查询回归与剩余阻断

重跑原SIFT1M图、64查询、5 beam的C4模拟验收，其中后48查询为validation。320条完整记录与冻结C4逐字节一致；validation总GPU诊断误差median 1.21%–4.03%、P95 2.26%–5.42%。这是对**原B2实测归档**的C4回归，没有重新测量B2，也不是C5争用模型的验收。

C5只补齐资源状态模型，没有依据未知容量编造延迟参数，因此本次新场景数值延迟门槛记为 `unsupported, not passed`。物理事务上限、多CTA共享服务模型及首轮cache干扰仍阻断校准；通过checksum/residency检查不能替代这些条件。

证据根目录：`gpu/evidence/resident-c5-validation-20261203/`；包括原开发、记录版开发、盲测、原始CTA时间、每次checksum摘要、独立audit、完整曲线CSV/PNG、负例/memcheck及C4回归。模拟器运行墙钟不作硬件延迟或QPS。
