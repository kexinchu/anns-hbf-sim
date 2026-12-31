# T107　独立复核

验证对象为 E032 的只读 OCP 地址边界、两种发布方式和启用或关闭 bank 串行感测的四个时钟。GPU 生产者与 Base Die 实现由其他工作者负责。复核使用 E025 的页与掩码、E023 的 CPU 有序答案、E031 的候选距离摘要与验证用事件堆。事件堆不链接生产控制器。

## 口径

- OCP §4.6 图 3、4 的主机将全局空间分给各通道，Base Die 将通道地址映射到 bank、die、block。该例设备逻辑单元 4 KiB，16 bank/die 和 4 die。§5.4.1 将块大小留给具体产品。E032 的 256 页/bank-block、每 bank 单一感测和 20 µs 均属于本次模型。在这组参数下，每秒最多启动 51.2M 次 4 KiB 页感测。[OCP v0.7.0 §4.6](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=22) · [§5.4.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=58)
- CPU 重构检查每个请求的通道、通道内 64B 地址、以 1KiB 为单位的长度，每批两条路径的 FP32 位模式摘要，以及有序前十的全部距离和 ID 键。原实现逐距离比较，新旧摘要用于审计。[检查程序](verification/scores.py)
- 独立事件堆仅使用 E025 页、每页引用、返回宽度，以及回放提供的发布时间和评分/释放事件。重演请求进入 bank、channel、接收器、ACK 后返还信用，复核每个前缀的首末实发、槽及排队账单。检查首次感测时刻取全批各请求最小值，记录每批最早 ACK。GPU 单队列不可抢占调度由评分组的就绪、归还和批次准入事件独立核验。生产费用、各段时刻从原始 CUDA 试次重建。[检查程序](verification/replay.py) · [独立介质堆](verification/bank_heap.cpp) · [生产者费用复算](verification/timing.py)

## 已执行

- verify-bank-fixture-001 退出 0。微轨迹同时包含跨两个提交批的同一物理 bank、空闲的另一通道以及同一通道的另一 bank。首先进入队列的命令可以晚于后续命令开始感测。两种时钟的最早感测、ACK 顺序及每 bank 等待与解析计算一致。[收据](results/verify-bank-fixture-001/run.json)
- verify-host-scores-001 独立还原了两遍的 31,143,678 个 CPU 重建请求，返回 70,922,326,016 B。逐批核对每条路径 80,870,579 个候选距离的摘要与 40,960 个排序键（两条路径合计）对应的摘要，两遍分别命中 9,735 / 10,240。每个 bank 号与地址边界均由 E025 页与 4 位行掩码还原。[收据](results/verify-host-scores-001/raw/run.log)
- verify-gpu-scores-001 从实际 GPU SQ 的地址与长度解码完整 31,143,678 个真实请求、核对两条路径每个批的距离摘要，并将 40,960 个真实键逐元素与 E023 CPU 答案比较。GPU 与独立 CPU 重建所得地址文件 SHA-256 都是 59f23e79dc143eeb3ddb661e84594d18909763754b792ff33d25d20b56409366。GPU 验证用 64 MiB 输入分片替代完整驻留语料，不参与生产图计时。全设备实际峰值 6,291,652,608 B。[独立核对](results/verify-gpu-scores-001/raw/run.log) · [正确性归档](results/scores-bounded-001/run.json)
- verify-replay-first-001、verify-replay-confirm-001、verify-replay-frozen-001 均退出 0。每轮从 448 个生产者试次重算全部门控和四臂的成本、准入、尾延迟、同 bank 等待及带符号差额。确认轮另外逐页独立重放 124,574,712 笔请求。所有 bank、通道、回写、ACK、前端和精排重叠账单与模拟器相符。[首轮](results/verify-replay-first-001/raw/run.log) · [确认轮](results/verify-replay-confirm-001/raw/run.log) · [冻结计时对照](results/verify-replay-frozen-001/raw/run.log)

## 结论

**PASS，适用于固定只读地址布局、两遍冻结 LAION 轨迹及声明的性能模型。** 确认轮分段每批节省 6.051 µs（允许并行感测）或 2.287 µs（每 bank 串行），bank 排队吃掉 3.764 µs，即 62.2%。首轮和冻结 E031 时钟分别吃掉 4.184 和 4.415 µs/批，方向一致。每遍 16 个同步 B64，因此 P99 是最慢批的延迟。确认轮两种情况下分段分别降低 P99 9.473 和 39.539 µs，FIFO 放大了 30.065 µs 的尾批收益。前者最慢批编号 14，后者编号 17。FIFO 两条路径平均每页均排队 379.260 µs，约 97.570% 的读要等待。跨请求累计的时间不能直接从端到端延迟中扣减。[确认轮逐批收据](results/replay-confirm-001/raw/batches.csv) · [差分](results/replay-confirm-001/raw/contrasts.csv)

**计时范围。** GPU 正确性运行和两次生产者计时均与已有显存驻留进程共享设备。首轮以一秒间隔采样，共 32 个样本，其中 18 个提供该进程的 SM 数值，6 个非零，最高 17%。确认轮 26 个采样均显示缺测，无法据此判断该进程闲忙。H200 及物理 HBF 尚未经实体端到端验证。原项目平均延迟目标为 10 ms，本轮 FIFO 两个方案均约 38.36 ms，不能凭小幅相对改善报告达到原目标。[首轮采样](results/gpu-shared-001/raw/gpu-process-samples.txt) · [确认轮采样](results/gpu-shared-confirm-001/raw/gpu-process-samples.txt)
