# T146 独立核验

2026-12-24 UTC，E040。以 E039 的无历史并列秩两遍为配对基线。审查者独立读取冻结的 GPU 命令、实退 ACK 和统计，不参与执行实现或参数选择。不在审查进程上计 GPU 或 CPU 性能。源文件和结果由执行方登记，复核在本目录保留异常与重试。

最终结论和首轮退回记录见 [T146 复审报告](review.md)。审查时钟、数据和费用的逻辑均在本目录独立实现。

## 事前判据

1. 仅允许并行标签的分组和发令/接收速率单独改变。容量、条带、缓存和物理地址保持不动。SG3 原配置必须复现两遍的 32 组时间与整条 ACK 序列。短独立反例要求同 plane 串行，同 bank 各 plane 和跨 bank 的时序符合当前假设。保持 OCP 严格同 bank 解释。不能把 SK hynix 模拟参数称为独立器件实测。
2. 从 1,024 条固定请求和 11,559,448 条页命令重算平均吞吐门槛、2 槽与整组评分导致的供给必要界、各组真实门铃及 ACK 计数。对照 CUDA 设备内存与主存口径、传输字节、数据与元数据、实测与外推。全量两遍独立达标要求每遍不超过 80,842,105,263 个 1/3 ps tick、均值不超过 10 ms、命中至少 9,735/10,240、联合显存不超过 7 GiB。若只重放命令，精度只能沿用 E039 并须给出数据不变条件。
3. 对原逻辑读序列独立计数，核对同一 8 MiB 擦除群组的合并、写成功后发布、读者排空前禁止回收、异常失效、过期确认、耗尽处理和资源冲突。公开首地址按 256 行 × 16 bank × 16 通道解释，每条带每 8 个公开块共享 8 个 plane 物理块。单次触发以 2,048 页为完整群组。目标不得覆盖前台介质或占用其他条带。未排空的维护不能作为可持续吞吐的证据。区分默认关闭、分散相位与压力用例。

## 独立来源核对

- [SK hynix America 论文 v2，§III-C 第 3 页](https://arxiv.org/pdf/2612.04793v2#page=3)给出同一个 bank 内不同 plane 可并行感测的示例。[表 III 与 §IV 第 4 页](https://arxiv.org/pdf/2612.04793v2#page=4)区分规范与设定。每 bank 八个 plane、每 plane 两个 latch、2 µs 感测、100 µs 编程、1 ms 擦除、每块 256 页与两条各 128 GB/s Core 都属于建模设定。这篇模拟论文不能为相同假设下的硬件误差作独立估计。
- [OCP 工作组](https://www.opencompute.org/projects/semi-private-workstreams/high-bandwidth-flash/)公开文档 v0.7.0 的 [§5.3.1 第 57 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=57)要求前一个同 bank 读完成后才发起 miss 感测，并保持同 bank 感测顺序。[§13.1.1 第 125 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=125)在应用示例中允许按并行 bank 或 plane 总数 N 条带化，没有定义 N 的值或放宽同 bank 规则。E040 的互斥键个数只刻画不同的内部仲裁假设。严格档依旧保留每 plane 两页缓存，且只持有到 Core 交付，不能据此声称覆盖全部规范语义。
- [§5.4.1 第 58 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=58)要求非 posted 写、写入 Core 成功后完成、同块按序、页零触发自动擦除。[§5.7 第 63 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=63)给出公开的块首及重写地址，并建议合并同块重复请求。[§11.5 第 118 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118)要求在线刷新与读避免同时向同一 die 发令，并明确读扰阈值由产品给定。这里每 10⁶ 次读的相位、内部复制、空闲组预擦除、读者排空和分片调度都需单列。主机把整个块重发还会引入额外链路成本。
- [SK hynix 2026 年 8 月发布](https://news.skhynix.com/en/hbf-at-fms-2026/)为档位声明。[Sandisk 的技术简报第 2 页](https://documents.sandisk.com/content/dam/asset-library/en_us/assets/public/sandisk/collateral/company/Sandisk-HBF-Fact-Sheet.pdf#page=2)列首代 1.6 TB/s、16 die 和 512 GB。保持原 47,347,499,008 B/1,024 次请求，仅按这档传输速率，最多 34,603.73 QPS。与本次 SG3 的介质几何和时钟不具备同配置可比性。[Sandisk FQ1’27 第 5 页](https://investor.sandisk.com/static-files/4ca97b6e-7da4-4d52-b4ac-0e80f462716f#page=5)披露首颗 HBF memory die 流片。以上资料没有给出目标产品同 bank 冲突、完整协议握手及持续并发的实测曲线。

## 独立算法

[稳定序列核对](baseline.py)读取 E039 两遍原始 SQ 和 ACK，重新检查地址、epoch、目的槽排列、门铃覆盖和 20,000 项全局信用。为每个公开键 k 累加前台页计数。相位为 (2,654,435,761k + 3,301) mod 1,000,000，按最后一个组 ACK 结算。事件真正开始时间另需计入该组 CQ 及评分等待。

[必要界](envelope.py)从组内不重复的实际逻辑页计算。在 k 路时，最忙仲裁键的页数 M 以 p mod (256k) 分组。即便该键下每个物理 plane 两个缓存位全可命中，并额外允许一个感测已经进行，组首发到收齐期间仍须至少有 max(0, M−16/k−1) 个完整 2.034 µs 区间。该组还必须经历 (n−1) 个发令间隔及 n 个 4 KiB 接收时间，三者取最大值。相邻组按单个发令口串行，同槽下一组最早在上组评分和返回之后才能开始发布。把两个槽的评分放宽成可全并行，忽略 Core 争用、其他组 bank 占用和大部分前端工作，保留每组自身的发布、CQ、最低评分及返回时间。由此得到该映射和这些下限下的乐观吞吐上限。它只用于排除不可能的性能点。

[短轨迹](limits_micro.py)用 50 ns 间隔发 16 页同 bank、依序轮转 plane 的冷页，使 32 ns Core 和 21.334 ns 返回序列化不再排队。每次感测的最早时间等于入队时间与该仲裁键前次完成时间的较大值。对照逐页感测、Core、解码、末拍并重建 ACK 时钟。四个另外的 12,001 页流逐项验证 1 µs 和 10 µs 半开滑窗的峰值。

[sweep.py](sweep.py)按原始账单重算 16 个完整窗口。通过分数构造评分损失增量并四舍五入，检查全部组收支、同时存活槽数、门铃、ACK 唯一性、回绕信用和关闭时刻。大窗没有每个 ACK 的绝对时刻，滑窗峰值针对短案例做逐事件对照，完整运行核对按服务时间推得的上下限。

[gpu_check.py](gpu_check.py)从 60 次计量（包括预热）的 1,920 组时间戳逐项重建时长。配对同一批、同一试验号、同一 GPU 设备内存中的无保护和有保护两项，五个差额取中位数再截负。记录名 000、010、100、110、011 顺序为映射主存标记、启用保护标记、是否生成 4 KiB 载荷。各栏均为以中位时长为分母得到的百万页/秒。

[维护事件核验](refresh_check.py)独立复算计划、每组发布与触发时刻，按提交事件是否先于快照重建每条物理命令。对每个维护事件，已冻结的旧页引用数减该版本已落位的页数必须等于原始日志中的旧引用数。另查每轮事务的感测、Core、编程、切换、擦除、排空和前台截点。完整轨迹记录了每次维护开始的在途读数量，没有记录所有前台发令时间，因此同 die 互斥另以独立状态机反例检查。

[媒体核验](media.py)从原向量文件按行号取数，检查全部迁移源。再核对 CUDA 轨迹、运行指纹、切换时旧引用和变址流量。原索引镜像、真实原始向量与 GPU 轨迹均为本地资料。

[收尾复核](closing.py)从 SQ 中的槽位和真实镜像独立拼出 172,491 页评分输入散列，验证四种顺序共 28 条微测记录、时钟交集及去预热统计。再逐文件对照离线包与原件，检查汇总的配对时间及排空值。

## 复算方法

在仓库根目录执行。需要完整的 E039 和 E040 本地归档。编译和短例必须指定新目录，不替换原始文件。

```bash
V=experiments/E040_sg3-sustain/verification
P=.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" -B "$V/baseline.py"
"$P" -B "$V/envelope.py"
"$P" -B "$V/limits_micro.py" repeat-001 --exe build-e040/cmake/anns_sg3_replay
"$P" -B "$V/sweep.py" limits-001
"$P" -B "$V/gpu_check.py" gpu-002
"$P" -B "$V/refresh_check.py" refresh-001
"$P" -B "$V/media.py" gpu-trace-001 gpu-trace-002 gpu-trace-003 gpu-trace-004
"$P" -B "$V/closing.py" --publication result-002
mkdir "$V/repeat-002"
g++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc "$V/roles.cpp" -o "$V/repeat-002/roles"
"$V/repeat-002/roles"
g++ -std=c++20 -Wall -Wextra -Werror -O0 -Isrc -isystem build-e039/eventlab-overlay/include "$V/refresh_probe.cpp" build-e039/eventlab/libhbf_eventlab.a -o "$V/repeat-002/test"
"$V/repeat-002/test" "$V/repeat-002/out"
```
