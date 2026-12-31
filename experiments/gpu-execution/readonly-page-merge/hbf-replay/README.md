# BIGANN 候选的 GPU–HBF 端到端延迟回放

测量区间从一批固定候选已经就绪开始，到 GPU 返回整批 top-10 结束。输入沿用 [CUDA 实验](../README.md) 的 BIGANN 基库前 65,536 个向量、前 256 条查询和同一候选排列。每批 32 条查询，每条 64 个候选。建候选和介质初始化均在计时区外。

## 结果

主扫描的 15 组配置各回放相同的 8 批，120 个配对中合并路径均更快。加上短感测区间的加密扫描和 1 ns 极限点，去重后共 35 个配置、280 个配对，279 个配对获益。图中百分比和时间分别是逐批配对的中位数，均已计入在线排序成本。详细结果见[汇总 CSV](summary.csv)和[逐批收据](batches.csv)。

![不同感测时间与在途页数下，合并相对逐候选读取的批延迟收益](latency.png)

- 在 2.72 µs、QD=8 的配置中，逐候选与合并的批延迟中位数分别为 798.7 和 724.5 µs。先逐批相减再取中位数，净省 76.4 µs（9.6%）。两条路径分别完成 1,022,208 和 897,408 条 64 B 响应，实际感测次数为 15,955 和 14,022。
- 主扫描中位数收益最薄的是 0.1 µs、QD=4。配对中位数省 9.1 µs，最小一批仅省 1.9 µs。其余条件固定时，按中位数计可容忍的总排序开销约 27.5 µs，当前为 18.432 µs。补充的[1 ns 感测极限点](fast-limit/summary.csv)固定 QD=4，保留完整页传输，八批中位数仍省 12.6 µs。该点可用 `--sense-us .001 --qd 4` 复现。
- 从与原 GPU 测量对齐的零等待对照可见，合并路径每批要额外花 18.4–21.5 µs 本地时间，包含排序、缓存处理和评分顺序的净变化。要获益，HBF 在整批关键路径上减少的等待必须超过这项代价。按各批实际少读的页数摊销，盈亏线是每少读一页节省 68–99 ns 的暴露等待。NAND 感测、Core 搬运和返回链路都可能与其他页工作重叠，不能直接以单页标称感测时间乘以少读页数。

## 哪一批少读了页却变慢了

加密扫描覆盖感测时间 0.05、0.10、0.15、0.20、0.40 µs，以及 QD 3、4、5、6。每个点的批延迟中位数都下降，但 0.20 µs、QD 5 只有 7/8 批获益。图中给出了每格最小的逐批收益，负数表示该批合并后更慢。[加密扫描汇总](short-latency/summary.csv) · [逐批耗时分解](short-latency/paired.csv)

![短感测区间的最小逐批净收益，以微秒计](short-latency/worst-batch.png)

第 5 批（查询 128–159）的填充数从 2,009 降到 1,784，少读 225 页。两条路径的端到端延迟分别为 291.09 和 292.67 µs。用端到端时间减去各自的实测 GPU 本地时间，可得合并减少的关键路径 HBF 等待为 19.92 µs。GPU 额外花费 21.50 µs，含 18.43 µs 的排序，因此这批净慢 1.58 µs。在这条固定轨迹上，单独把排序降到 16.85 µs 附近即可打平。每批的实际页数和排序预算都保存在 CSV，便于更换 GPU 分组实现后重新判定。

## GPU 与模拟器如何连接

1. 在 RTX 4060 Laptop GPU 上给原有 `read_score` kernel 的每个 warp 加可选记录，保存每次完整 4 KiB 填充开始前的页号和时间，以及 warp 的结束时间。普通 kernel 编译时去掉记录。每个缓存组一个 warp、一个页框，批内相邻命中正常复用。不同组的相对调度不假设等于候选数组的全局顺序。
2. 比对原始数据、查询和候选 SHA-256，核对两种策略全部 16 条批轨迹。9 次 CUDA 采样均逐缓存组核对缺页次序、查找及填充数，逐槽核对 FP32 平方 L2 和 top-10，距离参考来自原始 uint8 数据。共 15,972 次逐候选填充、14,022 次合并填充。每个 warp 的记录空间提前分配，采样只提供相对服务间隔。
3. 用九次采样相对时间的中位数构造每个 warp 的首个请求就绪时间、各次填充后到下一请求就绪的间隔及结束时间。分组路径用预先排好的序列采这些间隔，在第一条请求前另加原始实验的当批 GPU 排序中位数 18.432 µs。两条路径各自把本地服务时间等比缩放，使零 HBF 等待时的关键路径精确还原原始**无插桩、显存后端**的当批中位数。`instant` 在 16 条轨迹上检验这个恒等式。缩放保留相对服务间隔，不能校准换成 HBF 后 GPU 占用率或调度的变化。
4. EventLab 逐页合法写好只读镜像，每个策略、批次、格点均从相同初始状态重建。已就绪的缓存组按 FIFO 竞争全局页信用。同组最多一页在途，只有收到最终成功响应才释放信用并开始该 warp 的 GPU 本地服务。不同 warp 的 GPU 工作和 HBF 等待可以重叠。最后一个 warp 完成后，加上捕获到的尾部时间（含 top-k）。因而无需把 PCIe 后端耗时再叠加到模型上。
5. 每次填充通过实际的 `HostDriver`、`DeviceDriver` 和事件队列执行。模拟器核对地址对应的内容 token，记录端到端时间、实际在途峰值、成功返回的 64 B 命令数和物理感测数。每批有且仅有“页填充数 × 64”条响应，并且主机与设备排空。协议层传符号数据，实际向量和检索结果在 CUDA 捕获时核对。

每条压缩轨迹是一批的一种策略。首行保存镜像页数、缓存组数、排序时间、末尾时间和 GPU 总时间，随后每组一行，依次保存填充数、首次就绪时间和若干「页号、填充后的 GPU 间隔」对。文件时间单位统一为 ps。

## 配置和时间口径

| 参数 | 回放值 |
|---|---|
| 软件缓存 | 两条路径均为 64 组直接映射，每组 1 页 |
| HBF 地址映射 | 与仓库 rolling page server 一致，2 个主机通道，4 KiB 轮转，每通道 1 个 die、每 die 16 个 bank |
| HBF 服务 | AllRegular、非 burst 整页读、PayloadV3、UCIe Grade 1、Core 传输 16 B/ns。相同 bank 的感测顺序、设备页缓冲和共享链路由 EventLab 处理 |
| 扫描的读延迟 | 冷页 NAND 感测时间 0.1、2.72、8 µs。单页往返还包含排队、Core 和链路时间 |
| 扫描的 QD | 全批最多 1、4、8、16、64 个未完成的 4 KiB 页请求。设备命令额度独立于这个上限 |
| HBF 到 GPU 接口 | 把最终页响应视作 GPU 可访问的本地暂存页就绪，之后计入 GPU 实测的本地取页、评分和 top-k 工作。模型没有额外模拟暂存页写入显存时的控制器争用 |
| 状态与边界 | 只读、各批冷启动，无更新、错误或后台刷新。运行耗时是硬件模型与 GPU 实测的组合。Linux 进程墙钟仅反映模拟速度 |

同一格点内以批号配对。主指标为八个“逐候选耗时减去合并耗时”的中位数，百分比也先逐批相除。每个格点同时保留八批的最小、最大净收益和胜出批数。固定其余条件，某批可容忍的最大排序时间等于该批净收益加已计入的排序时间。分组路径必须先完成排序才能释放请求，因此单独改变排序开销只会平移这条路径的时间线。

## 复现

仓库内的 [16 条已验证轨迹](traces/) 足以在无 GPU 机器上重跑完整扫描。先按仓库根目录说明准备固定的 EventLab 依赖，使用 Release 构建。中间结果按模拟器可执行文件和解压后轨迹的 SHA-256 缓存。

```bash
d=experiments/gpu-execution/readonly-page-merge/hbf-replay
cmake -S . -B build-replay -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build-replay --target hbf_page_replay -j4
ctest --test-dir build-replay -R '^hbf_page_replay_contract$' --output-on-failure
python3 "$d/sweep.py" --binary build-replay/hbf_page_replay \
  --cache build-replay/receipts --out build-replay/results --jobs 8
python3 "$d/plot.py" build-replay/results/summary.csv
```

加密扫描及最小逐批收益图可以用相同的二进制和缓存复现。

```bash
python3 "$d/sweep.py" --binary build-replay/hbf_page_replay --cache build-replay/receipts \
  --out build-replay/short-latency --jobs 8 --sense-us .05 .1 .15 .2 .4 --qd 3 4 5 6
python3 "$d/plot.py" build-replay/short-latency/summary.csv --worst
```

如需重新捕获 GPU 工作间隔，用原实验的 BIGANN 文件及 CUDA、PyTorch、NumPy 环境运行以下命令。设备计时会随重新采样而变化，候选及每组缺页顺序须相同。`sweep.py --trace-dir` 可选用新轨迹。绘图另外使用 matplotlib。

```bash
nvcc -O3 -std=c++17 -arch=sm_89 --shared -Xcompiler=-fPIC "$d/profile.cu" -o build-replay/profile.so
python "$d/capture.py" build-replay/profile.so build-replay/traces \
  --base /data/bigann100m-gate/base.prefix --queries /data/bigann100m-gate/query.bin
```
