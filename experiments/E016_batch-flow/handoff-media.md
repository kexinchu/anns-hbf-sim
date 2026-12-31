# T035 · 批内分次发页的 HBF 模拟时钟

2026-12-16 UTC，media_sweep，H018/H019。只新增 [media.cpp](code/media.cpp)、[media_test.py](code/media_test.py) 和本交接。仓库 c58dd196480cca6343c08d92487a59fa3953a584，CPU i7-12650H，g++ 13.3.0，Python 3.12.3，NumPy 2.4.3。只用单线程 CPU 做单元检查，不占用 GPU 或另起正式实验。E016 的正式测量、预算判定、README 和元数据归协调者。素材来自已在本机留存的 E011 接收时钟和 E012 地址侧归档。

## 调用与边界

```cpp
extern "C" double replay(int n, const std::int32_t* pages, const double* ready_ms) noexcept;
```

每次调用从空队列开始，跨调用不共享状态。页号和就绪时间分别按连续 int32 与 float64 数组传入，各含 n 项。就绪时间以批起点为零，必须有限、非负、非降。同一时刻按输入顺序发页。页号非负，允许重复，重复页会重新计费。若要在后半批去重，调用方须过滤已经发过的页，保留每页最早的实际发布时间。返回值为**相对于批起点的最后落位时间，单位 ms**。例如整批 0.7 ms 发布且服务 0.25 ms，返回 0.95 ms，不能再把 0.7 ms 加一次。空批返回 0，非法输入、超出可表示时间或分配失败返回 NaN。原生指针指向内存的可读性、类型和长度由调用方保证。

```python
import ctypes as ct
import numpy as np
fn = ct.CDLL("/tmp/anns-hbf-media-e016.so").replay
fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p]
fn.restype = ct.c_double
pages = np.ascontiguousarray([1, 2, 20001], dtype=np.int32)
ready = np.ascontiguousarray([0.1, 0.1, 0.2], dtype=np.float64)
finish_ms = fn(len(pages), pages.ctypes.data, ready.ctypes.data)
assert np.isfinite(finish_ms)
```

同批两个组必须合并调用，否则会漏掉早组仍未归还的信用、bank 冲突和接收队列。若整批介质互斥，令前批最后落位相对本批起点的时间为 t，调用前将本批每页就绪时间变为 max(原就绪时间, t)。不能把原本早于 t 发布的所有组都额外平移 t。若允许多个批次同时占用介质，本接口只返回最后一个全局完成时刻，无法直接恢复每一批的完成时间。调用者负责处理跨批互斥，或另外实现逐批完成通知。

## 调度与精度

每页 4 KiB，物理页号对 20,000 取模选择读单元，对 16 取模选择通道。等价于每通道 1,250 个互斥读单元。每次 sense 20 µs，单通道 192 GB/s，全局接收端 3,000 GB/s，所有批内组共用一个 20,000 页的全局 QD 和一个接收端。采用与 [E011 sink](../E011_gpu-delivery/code/sink.cpp) 相同的每 ns 3,000 个 tick，sense、链路传输和接收落位依次为 60,000,000、64,000 和 4,096 tick。输入就绪时间四舍五入到最近 tick，持续占用信用到落位完成。接收和链路可同时服务不同页。

就绪时间非降，因此先进先出的下一页必然与最早释放的信用配对。接收端串行，链路完成时即可确定该页将来的落位时刻。以该将来时刻预定下一页的最早准入，实际开始感测还要等页发布时间和相应 bank 同时可用。这样不用为每一页再压入一次释放事件。单个接收端已排定工作的先后不会被后来者改写。事件队列按线程保留内存，调用时清空全部状态。没有额外的增量跨批状态。

## 测试与限制

以下命令从仓库根目录执行，均退出 0。

```sh
g++ -Wall -Werror -std=c++17 -fPIC -O3 -shared experiments/E016_batch-flow/code/media.cpp -o /tmp/anns-hbf-media-e016.so
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -B experiments/E016_batch-flow/code/media_test.py --real --benchmark-pages 10000000
```

35 次同时就绪与恒定偏移直接对照 E011 的 deliver，设置 write_ticks=4096。29 个场景对照 Python 二叉堆，参考路径显式处理逐页发布、感测、传输、落位和信用归还。另有 11 个解析式检查、10 个空批及非法输入检查。以上计数有交集，含 E012 的 18 个实际 LAION 30M p35 批次，完整副本与单份都覆盖。检查项包括同 bank、同通道、不同通道、QD 19,999/20,000/20,001 及额外两页的落位信用临界点、稀疏与分组发布、相同页重复、分钟级间隔和最大非负 int32 页号。全部预期值一致。基础测试不加 --real 时不依赖 E012 地址文件。

定时样本重复 153 批同一组伪随机升序页，每批 65,536 页，8 组发布时间，单线程重放 10,027,008 页耗 0.9966 s，约 10.06 百万页/s。按此粗估 3.5 亿页约 35 s，实际密度、分组和机器负载会改变耗时。只表征 CPU 模拟器的运行成本。3,000 GB/s 是接收情景假设，未测真实 DMA 或模拟与 GPU 并发时的显存争用。该模块不包含路由、描述符生成、提交同步、完成确认、精排及显存预算。这些阶段由 E016 上层计入。

交接时 media.cpp 的 SHA-256 是 42ef67b8af5e6e05f6cc9aea026ba1aadf9b401543c06eb3ae0201bbaafe3849，media_test.py 是 aa0eef60cb83665fb1516424cf00d50f1db8dd80db3e667218a25abfa38cea56。本项为实施者单元自检。跨批调度和实验结论需 E016 独立复核。
