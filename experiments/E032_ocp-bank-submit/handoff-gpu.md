# GPU 发页接口与复现

整批沿用 E030 的静态行位图、前缀计数和全表发令。分段沿用 E031 按有序槽号裁剪 CTA 的生成器，完成该段时按 release 语义发布 epoch。E032 在两种生成器写 16 字节 SQ 的位置使用同一编码，不增加逐段转换或主机拷贝。E030/E031 的默认入口仍使用原始协议。

| SQ 字段 | 单位与内容 |
|---|---|
| x | 通道内 64 B beat 地址，含连续回传范围起点，每行向量 1 KiB |
| y | 批内返回目的槽 |
| z | 低四位是通道号，高位是本页连续回传的行数，允许 1–4 行 |
| w | 批次复用的 epoch |

部署比较使用整批和 262,144 页一段。静态语料按 4 KiB 整页在 16 个通道间轮转，GPU 写入 x、z 时仅需全局页号及行掩码。只读模拟器消费流是小端 `uint32[N,2]`，逐个取实际 CUDA SQ 的 x、z 两个字，其余字段在导出前逐项核验。E025 的 `trace.npz/cuts` 划分 32 批。GPU 回传验证使用 `address.hpp` 的设备映射和独立构建的稀疏 NAND 介质索引，后者以通道、die、bank、block、块内页的顺序布置 4 KiB 页。只装入实际 posting 对应的 FP16 行，逐一比较设备 ID、完整候选距离的 FP32 位模式与有序 Top-10，并与 E031 原始哈希对照。

GPU 运行以仓库根目录为工作目录。每次须使用新的运行 ID，预约者持有项目 30M GPU 锁并记录在场计算进程。两遍查询复用相同 1,024 条请求。

```bash
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
E=experiments/E032_ocp-bank-submit
P=.venv/bin/python
"$P" -B "$E/code/record.py" repro-scores gpu "$P" -u -B "$E/code/gpu.py" scores '{raw}'
"$P" -B "$E/code/record.py" repro-timing gpu "$P" -u -B "$E/code/gpu.py" timing '{raw}'
"$P" -B "$E/code/record.py" repro-confirm gpu "$P" -u -B "$E/code/gpu.py" timing '{raw}' --reverse
```

全量打分工具每完成一批会落盘 score、top-10 哈希。可在运行期间使用 E031 的 `code/prefetch_fixture.py <正在打分的运行目录>` 发出只读文件缓存提示。生产计时图不读取语料磁盘数据。每一档预热 2 次，测量 7 次，以独立无探针 CUDA 图计总耗时，以带 globaltimer 的配对图计逐段发布时间。GPU 单卡上限为 7 GiB。

首次预约 scores-001 检测到设备上已有外部计算进程，占用 5,256 MiB，按原资源策略退出；未生成 CUDA 性能样本。

`cuda-build-002` 用 NVIDIA NVRTC 为 sm_89 离线编译了两个 ABI 的完整生产者与接收/精排程序。四个 ELF cubin 和精确字节数保存在该次 raw 中。此前 `cuda-build-001` 的 CuPy 编译包装层返回的字节缺少二进制末尾零字节，归档保留，执行文件以直接调用 NVRTC 的 002 为准。离线编译不代表执行了 GPU kernel。

若独占设备正在服务别的进程，可在项目锁内运行 `gpu-shared-check` 仅核对功能。以 `gpu.py scores '{raw}' --low-vram` 选择 4 GiB 主机媒体镜像和 64 MiB 设备输入及返回块；每个实际发令的通道内地址仍在 GPU 上通过 Base Die 地址解码后读媒体，再精排。设备初始余量、并存进程和全卡峰值留存在收据与 scores.json。这个分支禁止计时。

在共驻进程存在时，单独的 `gpu-shared-timing` 可运行 `gpu.py timing '{raw}' --co-resident` 取得诊断值。仍持项目锁，给显存池设置全卡 7 GiB 限额减 192 MiB 余量，按批检查实际全卡用量，并记录运行窗口的进程采样。确认轮增加 `--reverse`。性能解释需带上共驻条件。

`scores-bounded-001` 退出 0，耗时 408.72 s。32 批、每臂 80,870,579 个候选距离与 2,048 套有序 Top-10 和 E031 原归档逐批一致。31,143,678 个实际地址的 x、z 两个字逐一核对并比较两臂，`commands.bin` 共 249,149,424 B，SHA256 为 `59f23e79dc143eeb3ddb661e84594d18909763754b792ff33d25d20b56409366`。实测全卡驻留峰值 6,291,652,608 B，含后台服务。

| 共驻运行 | 整批、分段首发 µs | 配对首发提前 µs | 整批、分段无探针图 µs | 分段增加的配对生产费用 µs | 其他进程的 SM 采样 |
|---|---:|---:|---:|---:|---|
| [首轮](results/gpu-shared-001/raw/timing.csv) | 302.43、135.17 | 167.10 | 313.48、331.21 | 17.52 | 32 次中 6 次为正值，最高 17%，14 次显示 `-` |
| [确认轮](results/gpu-shared-confirm-001/raw/timing.csv) | 316.77、139.49 | 177.09 | 324.84、341.77 | 17.26 | 26 次均显示 `-`，未获得可量化的 SM 占用读数 |

每批取 7 个 trial 的中位数，再对 32 批均值；“配对”列先在同一 trial 相减。来源分别为 `first_us` 和 `production_event_us`。两轮各有 448 个计时样本，峰值全卡用量均为 6,369,247,232 B。两次均持项目排他锁，另一驻留进程保留其 GPU 内存，因此均按共享设备诊断解释。全部运行结束后额外的独占重试监视已结束，项目 GPU 锁已释放，无独占计时样本。

离线编译 002 早于有界介质输入的参数扩展；实际执行的 GPU 源码和编译输入以 `scores-bounded-001` 及两轮 timing 各自的 `raw/source.tar.gz` 为准。
