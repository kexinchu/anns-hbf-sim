# T093 · 实时 IVF–RaBitQ 查询与两级页请求

## 范围

[`code/live.py`](code/live.py) 负责成对采样，[`code/live_host.cpp`](code/live_host.cpp) 提供预分配的 C++ 主机规划器。GPU 队列与端点在 [`code/pages.py`](code/pages.py) 及 [`code/pages.cu`](code/pages.cu)，介质模型与服务时间由 T094 回放。这里实现只读地址换算、请求合并、提交、应答落位及消费。

每批 4 条查询共用一次实时 [native IVF 初筛](../laion-ivf-rabitq/scale/bench.py)，在 30M 数据和 nprobe=350 下各产生 512 个候选。6.5M 热前缀外的长码按 `7_500_000 + id // 8` 取页。沿用 [Spill 的解码公式](../laion-ivf-rabitq/scale256/spill.py) 和原始 [refine GPU 内核](../laion-ivf-rabitq/scale256/refine.cu) 得到每查询 256 个细排候选。第二级按 `id // 4` 取原始 FP16 向量，调用原始 FP32 L2 核输出有序 top-10。两级按先解码、后精排的依赖顺序执行。

| 策略 | 页规划 | 提交与应答 |
| --- | --- | --- |
| `host` | D2H 获取候选，NumPy unique、逆映射、按位或 | 复制槽映射、描述符和 doorbell 到 GPU，端点返整页 |
| `native_host` | 相同的 D2H，C++ 对 24 位页号做三趟稳定基数排序，调用者预分配 scratch 与锁页输出 | 同上 |
| `device` | GPU 根据 GPU 候选向同一队列发布请求 | 端点返整页 |
| `device_span` | 同一 GPU 规划器 | 每个已感测页仅返首个至末个所需记录之间的连续字节，包含区间内空洞 |

端点的 backing 为从原库预载的真实字节。两级都用初筛全集构造所需 backing 的上界，两个阶段的实际提交均由各自候选生成。GPU 端点查询 backing 并按描述符写入槽。验证在每条策略执行结束之后进行。

## 计量与验证

- `scan_us` 用主机单调时钟计入真实初筛、输入拷贝和 GPU 完成。在每个配对策略中均加回同一份初筛耗时。GPU 在同一流上用 CUDA events 记录两次规划、两次代理返回、长码解码及精排排序。两种主机规划器的 event 间隔包含等待 CPU 发布元数据的时间。
- `post_scan_wall_us` 计至 top-10 返回调用者。`sw_us = scan_us + post_scan_wall_us - proxy_code_us - proxy_raw_us`。HBF 回放只替换两段 GPU 代理读取，其他实际查询开销原样计入。此计量包括 Python/CuPy 提交，W1 每批串行。
- 测量后检查两级 doorbell、完成 epoch、页集合、每个候选的落位、行掩码及返回字节。span 模式检查完整返回区间与 backing 字节相同，也检查区间外保留执行前的填充值。
- 四路逐候选 ID、GPU L2 和有序答案精确一致。另按候选 ID 取源向量，在 CPU 独立计算全部 L2 并核对 top-10 距离，允许 FP32 归约顺序产生 `rtol=2e-6, atol=1e-6` 的数值差。CPU 有序 ID 的精确匹配数单列。训练外查询取 Bench 表 256..1279，真值取相同索引的前十。每批轮换四路执行顺序，第二遍反向轮换。

## 产物与复现

- `raw/batches.csv` 按 `pass,batch,policy` 保存计时、页传输及有效字节、Recall 命中数、CPU 排序精确匹配数、各策略各自的候选与分数及结果 SHA-256，以及对应的 `trace_index`。
- `raw/pages.npz` 中 `{code,raw}_pages` 是请求页列，`{code,raw}_masks` 是对齐的行掩码，`{code,raw}_offsets` 是整数 CSR 边界，按 `trace_index` 取段。
- `raw/outputs.npz` 保留每遍按批序联结的真实 512 个候选、256 个细排候选及 L2、GPU 和 CPU 的 top-10，以及单份真值。`raw/summary.json` 给出设备、软件、显存、查询摘要和历史候选/答案顺序的差异计数。
- 编译器只在采样前生成一次本机共享库 `raw/live_host.so`。已用 `-std=c++17 -Wall -Wextra -Werror` 编译并在 CPU 对照九种输入，覆盖重复记录/页、热前缀、全热输入和 2048 候选。实验运行由协调者持锁执行，并由 T095 基于原始文件进行复核。

从仓库根目录运行，目标须为全新运行的 raw 目录。

```sh
source experiments/laion-ivf-rabitq/scale256/strongdram/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
flock build/laion-ivf/scale/data/30m.gpu.lock .venv/bin/python -B \
  experiments/E029_ivf-device-pages/code/live.py NEW_RAW_DIR \
  --n 1024 --passes 2 --warmup 4
```

协调者的 [四策略预检](results/smoke-002/run.json) 已完成，包含两批预热与 16 条留出查询。页内容、队列落位、距离与答案校验全部通过。GPU 显存峰值为 6,900,744,192 字节。与历史回放相比，三条查询的 256 个细排候选序列发生变化，全部有序 top-10 相同。每批四路验证用的是该批实时初筛输出。性能分析采用后续正式运行。

真实 HBF 控制器的 doorbell、DMA、页感测和区间读协议仍需硬件验证。此处给出的实时读路径、数据与 GPU 开销，可与同一查询的介质时序模型组合评估条件端到端时延。
