# 跨模型逐页复制与保持刷新

在 EventLab 和固定提交的 FlashLab HBFSim 上执行同一串物理请求。每页先从源块读 4 KiB，等完整返回后向目标块写 4 KiB，等写响应后才读下一页。物理地址固定为 channel 0、die 0、bank 0，源块 0、目标块 32，页号从 0 开始递增。两边都是双通道、每通道 2 die、每 die 16 bank、每 bank 64 块、每块 256 页、速度档 1。源块已安装，目标块是从未编程、未声明预擦的备用块。本次三项介质时间是对照输入。OCP §5.4.1 第 5 项规定了从主机观察到的 page-0 自动擦除，§11.5 说明读扰和保持刷新的主机责任。[OCP，p.58](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=58) · [OCP，p.118](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118)

基准取 tR = 4 µs、tPROG = 75 µs、tBERS = 2,000 µs。前两列从首个物理页请求发出计至最后一个页编程完整响应，同一时刻接续下个请求。末列另外启动真实的本地 `rolling_page_server`，由保持期限触发一次迁移，计同一源块的 START 至 COMMIT。这条路径走主机的 4 KiB HBM 暂存写和读；还包括控制器发令、数据发布、HBM 状态等差异，不能把两个本地计时之差全部归入 HBM。首源页热的场景在计时前完整读取一次该页，然后再触发复制。

| 复制请求 | EventLab 物理路径，µs | FlashLab 物理路径，µs | 本地保持刷新，µs |
|---|---:|---:|---:|
| 1 页，冷源 | 2079.684 | 2079.723 | 2079.921 |
| 1 页，首源页热 | 2075.428 | 2075.413 | 2075.651 |
| 4 页，冷源 | 2318.734 | 2319.121 | 2319.642 |
| 4 页，首源页热 | 2314.479 | 2314.811 | 2315.372 |

在 4 冷页上，两种物理路径的时间相差 386.83 ns。拆分后，EventLab 的一次冷读为 4.342 µs，page-0 写为 2,075.342 µs，其余页写各为 75.342 µs。FlashLab 相应为 4.401、2,075.322 和 75.399 µs。两边每次成功的初次复制均只对目标块擦除一次。本地按页检查读回的全部 64 个传输 token；FlashLab 使用写入请求、物理感测/编程计数及目标块独立 PEC 快照，每次操作前后核对。这条 FlashLab 接口没有对应用层返回逐字节数据。[逐点、逐页测量结果](result.json) · [FlashLab 原始物理请求与可写区检查](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/src/physical/simulation_session.cpp#L824-L866)

## 介质时间和预擦状态的对照

分别把 tR 从 4 提到 8 µs、tPROG 从 75 提到 100 µs、tBERS 从 2,000 降到 1,000 µs，其余固定。两套物理路径和本地保持刷新路径的总时间斜率一致。表中三个数分别是对应时间增加 1 ns 后，复制时间增加多少 ns。这个检查能区分多计一次擦除、漏计一页编程、热页仍重复计感测等问题。

| 复制请求 | tR 斜率 | tPROG 斜率 | tBERS 斜率 |
|---|---:|---:|---:|
| 1 页，冷源 | 1 | 1 | 1 |
| 1 页，首源页热 | 0 | 1 | 1 |
| 4 页，冷源 | 4 | 4 | 1 |
| 4 页，首源页热 | 3 | 4 | 1 |

FlashLab 另外提供安装镜像的预擦先验。显式开启 `hbf-initial-free-blocks-erased` 后，使用同一物理地址，一次冷源读取及首次 page-0 写共 79.799 µs。目标块 PEC 增量为 0，把 tBERS 从 2,000 降至 1,000 µs，耗时保持不变。本地服务使用每次 page-0 自动擦除的模型。这个单方对照适用于安装时预擦的全新块，运行中退役且仍保留旧数据的块有不同的初始物理状态。[FlashLab 的预擦先验和适用范围](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/docs/reference/model.md#L78-L94)

FlashLab 原始物理路径在本实验没有地址映射查询、内部 GC 或主机 HBM 活动。它检验设备请求的因果顺序和介质工作量。FlashLab 初始化源 plane 的首块为可读的静态数据，本地在计时前实际编程所需前缀。本地保持刷新另外核验了目标映射和最终生成号。结论限于成功、单 bank、串行整页请求。分片超时、并发争用及实际硅片时间仍需要各自的证据。

## 复算

使用工作区已配置的 CMake build、带保持和物理追踪的服务和固定提交 `8ab183cc511770649c084eb58b048aabfc60afbc` 的 FlashLab 构建。脚本会临时编译本地物理复制驱动，核对 FlashLab 版本，记录服务、EventLab 库和 FlashLab 可执行文件的 SHA-256。[测量脚本](replay.py) · [EventLab 复制驱动](eventlab_copy.cpp)

```bash
cmake -S "$FLASHLAB_SRC" -B "$FLASHLAB_SRC/build" -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$FLASHLAB_SRC/build" --target hbfsim -j4
python3 calibration/hbf-migration-cross-model/replay.py build build/rolling_page_server "$FLASHLAB_SRC" /tmp/hbf-migration-cross-model.json
```
