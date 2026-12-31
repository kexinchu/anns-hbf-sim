# 两套 HBF 模型的冷读、热读与同 bank 串行时间

在两个独立可执行文件中固定 4 KiB 页、两个通道、每通道两颗 die、每 die 十六个 bank、每块 256 页，以及 grade 1。EventLab 先编程镜像，FlashLab HBFSim 声明各 plane 的第一个物理块为静态数据。相同物理五元组在两套工具中的线性地址编码不同。每个场景单独启动，关闭读刷新。EventLab 的计时边界为主机发出需求读到 HBF 返回完整数据，排除随后的 HBM 暂存和读取。FlashLab 使用原始物理读的完成事件。[本地回放](replay.py) · [FlashLab 公开版本](https://github.com/FlashLabAE/HBFSim/tree/8ab183cc511770649c084eb58b048aabfc60afbc)

| 工作负载 | 预期每增加 1 ns 感测时间时增加的响应时间 | EventLab，tR=4 µs | FlashLab，tR=4 µs |
|---|---:|---:|---:|
| 单页首次访问 | 1 ns | 4.342 µs | 4.401 µs |
| 完成后再读同页 | 0 | 0.086 µs | 0.091 µs |
| 同一 bank 同时读四个不同页 | 4 ns | 17.110 µs | 16.401 µs |
| 同 die 四个 bank 各一页 | 1 ns | 5.110 µs | 4.657 µs |
| 同通道两颗 die 各一页 | 1 ns | 4.427 µs | 4.486 µs |
| 两个通道各一页 | 1 ns | 4.342 µs | 4.403 µs |

两套实现对各组的冷读/命中判定一致。将感测时长从 1 改到 4 再改到 8 µs，两段独立斜率均符合表中预测，绝对误差低于 10⁻⁶。两套模型保留各自的后端流水和传输参数，因此截距不同。同 bank 四页在 EventLab 的发令时刻间隔为 4.256 µs，每次感测完毕再占用 256 ns 的 16 B/ns core link，之后 bank 才释放。FlashLab 分别为阵列、lane 和页缓冲预约服务，四页相对单页只增加 12 µs。此对照确定了分歧发生在哪个阶段，真实产品的相应流水深度仍需实测。[逐点时间及事件](result.json) · [FlashLab 阵列与传输调度实现](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/src/host/hbf_controller.cpp#L10036)

## 复算

使用包含 `FG-ISSUE` 与 `FG-COMPLETE` 追踪的本地服务。以下命令假设已经取得指定提交的 FlashLab 源码，`FLASHLAB_SRC` 指向它。脚本也支持本地证据目录中的 GitHub 源码包，使用包内 Git commit 注释核对版本。结果记录两个可执行文件的 SHA-256。

```bash
cmake -S "$FLASHLAB_SRC" -B "$FLASHLAB_SRC/build" -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$FLASHLAB_SRC/build" --target hbfsim -j4
python3 calibration/hbf-read-cross-model/replay.py build/rolling_page_server "$FLASHLAB_SRC" /tmp/hbf-read-cross-model.json
```
