# T056 · 可调在途窗口与分组预留

2026-12-16 UTC，service，基线 `c58dd196480cca6343c08d92487a59fa3953a584`。本任务只修改 [service.cpp](code/service.cpp)、[test_service.py](code/test_service.py) 和本交接。E021 整体元数据、归档运行与实验判据由协调者管理。未创建性能运行，未占用 GPU，测试为单线程 CPU 差分。

## 时钟与参数

- 由 [E020 原顺序分组版本](../E020_return-path/code/buffered.cpp) 扩展。沿用 [E020 控制器](../E020_return-path/code/variable.hpp) 的 20 µs 感测，单一全局 20,000 在途页，按实际 1–4 行回传字节更新通道完成与接收时钟。整页与连续范围只需给定不同的 `lanes` 指针。只有收到本页最后一个字节才归还一项 QD 信用。
- 入口 `int buffered(nb, grain, cap, window, meta, work, pages, refs, lanes, log, stats)`。第四个整型输入现在代表在途批次 W，固定控制器的额外读出时间为零。grain 和 cap 都以物理 4 KiB 页计。cap 至少能容纳一组。组间不强制排空，首个请求提交前预留一整组，尾组不足也占整组。辨别组完成使用原页表索引，只有先前各组均已就绪，才将该组加入 GPU 就绪队列。执行完本组的 CQ、精排、归并和释放，再将整组 HBM 槽位归还。
- 起始准入 min(W, nb) 批，每次末组释放时再准入下一批。GPU 作为一个不可抢占的执行队列，先消费已就绪的组，否则执行已准入批次的前端。距离核按与真实接收写入重叠的时长积分，其他费用依照调用方的工作表。所有批并发共享同一控制器。并发于批次间发生，单批内严格按原页序分组和评分。
- `meta` 与 `work` 逐行输入以及日志格式与 E020 相同。批次元数据每行 10 项，第 10 项是该批各组在 `work` 中的起始行。工作量每组 6 项，调用者为每批预留 ceil(n/grain) 行。输出日志按实际执行顺序排列，每组 26 项。跨批完成可能乱序，建议按日志头两列的批 ID 和组序分析。另有每遍 10 项统计，包含墙钟、有请求在途的时间、池阻塞、其余未满 QD 时间、满 QD 时间、在途积分、预留峰值、QD 峰值、确认页数与接收忙时。池阻塞、其余未满 QD 与满 QD 三项之和等于墙钟，不能再叠加 GPU 空闲时间。
- 调用方应给出严格正的每组距离工作、分配足够的输出行，并在成本表中保留通知和前端费用。硬件时钟校验不涵盖这些费用的标定。窗口增大时还需另行核算每个在途批次的元数据、页表和评分工作区。

## 差分和回归

仓库根目录按下列命令执行，退出码 0。环境为 GCC 13.3.0，C++17，Python 3.12.3，项目兼容环境 NumPy 2.5.5。检查到计算进程列表为空。用专用 CPU 锁及 GPU 共享排斥锁避免干扰实机计时。两个动态库只在临时目录内编译。

```sh
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
flock /tmp/anns-hbf-e021-service.lock flock -sn build/laion-ivf/scale/data/30m.gpu.lock env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 15 .venv/bin/python -B experiments/E021_software-feed/code/test_service.py --archive
```

测试输出如下。

```
PASS synthetic 48 cases, 2662836 pages, 8 W2 exact matches
PASS archived W2 4 passes, 62287356 pages, full and span exact matches
```

48 个合成案例覆盖 W 等于 1、2、3、4、6、9，单槽、非整数倍容量、跨段、尾组、不同回传长度和饱和 QD。核对准入与完成、段内顺序、每段计数、槽位、GPU 串行总工作与 HBF 载荷守恒。W2 的 8 个案例与 E020 控制器及旧调度程序的 26 列逐组时间线和 10 项统计完全一致。另从 E016 页号、E018 分段费用、E019 归属、E020 掩码重建历史输入，整页与最小连续范围各两遍的日志和统计与 [E020 历史输出](../E020_return-path/results/primary-001/raw/timeline.npz) 逐值一致。

此处确认窗口与费用的执行语义，未据此判定 H028 或 H029。下一步由协调者接入 E021 的实测前端，按相应的 W 和池容量重放，并检查每一遍的有效带宽、时延和容量是否分别达标。

| 文件 | SHA-256 |
|---|---|
| E021 service.cpp | 915c2f6a22d35f9f0ccaa450d273faa4b62a6e6c7273bd410a5196a81652c110 |
| E021 test_service.py | df7953108000938155e41f3083bef8e71759527600bce8c3ec582daf4456114f |
| E020 buffered.cpp | 114cfda496ef79adcb316df01c5ee4367201ff6e3895073104b2ab04c889adae |
| E020 variable.hpp | b71f25ea73c6cd361dba1150479213a5051829920008b288ae0c63cea0c82100 |

## T056 补充 · 组内读单元调度

协调者于 2026-12-16 UTC 追加范围，新增 [bank.cu](code/bank.cu) 和 [gpu_bank.py](code/gpu_bank.py)，先前的 service.cpp 与 test_service.py 未改动。只在 2 GiB 组内重排发送描述符，一次覆盖 2 组，最后一组可能未满。页面的原目标地址、CQ 计数、epoch、页表和评分顺序全部沿用原路径。这是固定已发布页表上的软件调度，输入只包括当前批次的原始页表、描述符和页数。

每个槽的读单元由页号模 20,000 得到。同组同读单元内通过原子累加分配一个轮次，按轮次和读单元编号依次输出完整 16 B 命令。每轮每个活跃读单元至多发出一页，按读单元编号排序也使连续编号交错分布到 16 个通道。设备只清空两张计数表和溢出标记。轮次网格读取条件为该读单元计数大于当前轮次，其他网格位置不会读取。每轮分为 40 个 512 宽的块，先计算非空数，再用每组一个块完成前缀和，最后把有效描述符收集到输出队列。若任一组中任一读单元超过 64 个请求，整个批次回退原队列顺序，无需主机同步或事先读取统计量。

一次前端串行发射重排可共用一个工作区。原始 SQ 与重排后 SQ 交换角色，避免按 W 额外复制队列。新增空间如下。

| 项目 | 字节 |
|---|---:|
| 2 × 20,000 计数及溢出标志 | 160,004 |
| 两个 64 × 20,000 的 int32 槽位索引 | 10,240,000 |
| 5,120 个块计数及原位前缀 | 20,480 |
| 一个额外 SQ，1,048,576 项，每项 16 B | 16,777,216 |
| 合计 | 27,197,700 |

建议预算按 28 MiB 取整。上述复用假定原先各在途窗口已有独立 SQ，写入完成前不会覆盖任何正在使用的描述符。不能据此对多个并发执行的独立重排内核只收取一份工作区费用。

### 标定接口与检查

从仓库根目录用项目锁和新的运行 ID 调用 `bash experiments/E021_software-feed/code/reserve.sh <新ID> gpu_bank`，由协调者负责登记和执行。脚本只接收新归档 raw 目录。采样前用 64、65 个同读单元页检查边界和回退。每批前 3 次预热，后 7 次选择墙钟中位样本并保存其实际排列。该排列是原批局部槽号，原子分配的同一读单元内部顺序不保证跨次相同。重放时在每批范围内同时按这一排列重排页号、逻辑记录数和返回行宽，评分仍按原槽。CPU 对中位样本核对双射、逐项 16 B 内容、组范围、读单元输出序列和溢出条件。标定中使用真实连续范围描述符，整页描述符仅地址字段编码不同，内核根据页表而非描述符地址判定读单元，完整复制所有 16 B 字段。

`cost.csv` 的每行含 i、rep、lo、n、j、warmup、chosen、overflow、wall_ms、zero_ms、place_ms、count_ms、scan_ms、pack_ms、kernel_ms、workspace_bytes。以 `chosen=1` 行配对同一批次的 `{i}.i32`。归档费时从零表之前到最终队列写完和同步，包含五个内核的主机提交。原始页表、完整输入描述符和发布门铃已由主路径计费。验证与输入装载在计时外。五个内核分别有 157、4096、5120、2 和 5120 个线程块，线程块大小为 256、256、512、512、512。kernel_ms 是五段 CUDA Event 的区间和，有可能含启动间隙。若用事件做目标卡投影，应保留扫描小网格、未解释的墙钟成本，另报完整 wall_ms 的保守对照。该计费与专门的 Nsight 内核剖析有区别。

### 本任务实际执行

按协调者要求未运行 GPU。对 gpu_bank.py 用 Python 内置 compile 执行静态语法检查，退出码 0。以 `flock /tmp/anns-hbf-e021-service.lock nice -n 19 .venv/bin/python -B` 通过 ctypes 加载项目已有 libnvrtc.so.12，用 `nvrtcCreateProgram`、`nvrtcCompileProgram` 和 `nvrtcGetPTXSize` 离线编译 bank.cu，参数为 `--std=c++17 --gpu-architecture=compute_89`。NVRTC 返回 0，无诊断，PTX 长度 12,708 B。后续 CUDA 计时、校验和模拟结论以协调者正式归档为准。

| 文件 | SHA-256 |
|---|---|
| bank.cu | 3338529ba78159a38a4e373b994e16e8667187ddb7b3cd3edf4b6043e2f79e76 |
| gpu_bank.py | 62369374b6bf520f49ce32647da179f41886b0c2e417c9bc3683a194426c2ba8 |

### 协调者标定后的只读核对

[bank-001](results/bank-001/run.json) 由协调者执行，退出码 0。只读核对 [cost.csv](results/bank-001/raw/cost.csv) 和 32 个排列长度，共 320 次样本无溢出，96 次预热，32 个中位样本均由对应的 7 次正式墙钟中位数选出。累计 31,143,678 个槽。32 个中位样本的实机平均墙钟为 265.153 µs/批，事件总和 258.889 µs/批，五段分别为 9.047、80.340、23.810、3.815、141.877 µs。收集完整命令写回占整段墙钟的 53.5%。是否值得使用取决于同轨迹的 HBF 等待和争用能否抵消软件费。
