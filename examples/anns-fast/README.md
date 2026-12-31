# Example · ANNS 快速性能模型

这个示例保留历史研究的复现方法。正式 HBF 时序统一使用 [EventLab 详细协议模型](../../experiments/E036_detailed-hbf-p0/README.md)。默认构建和正式验收都不包含快速模型。打开示例只额外生成独立程序和库，详细模型的实现和参数保持不变。

## 单独运行旧自检

在仓库根目录按[项目说明](../../README.md#reproduce)准备依赖后运行以下命令。使用单独构建目录，避免误用旧的二进制文件。

```sh
cmake -S . -B build-example -DANNS_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-example --target refresh_open anns_fast_read_example -j 2
ctest --test-dir build-example -L '^example$' --output-on-failure --no-tests=error
```

Linux 下的产物位于 `build-example/examples/anns-fast/`。自检只覆盖旧的刷新示例。旧研究依赖的归档源码和数据仍在原位置，已有运行的清单、哈希和相对路径保持不变。

| 归档 | 用途 | 不能从中推断的结论 |
|---|---|---|
| [hbf_read.so](../../experiments/laion-ivf-rabitq/hbf_read_model.cpp) | 固定槽位与开销的只读页估计 | 实际命令数、每通道命令信用、协议往返时间 |
| [refresh_open](../../experiments/laion-ivf-rabitq/refresh_open.cpp) | 开放到达与维护策略示例 | 目标器件的刷新代价和稳态 P99 |
| [30M 优化汇总](../../docs/anns-optimizations/README.md)、[E031](../../experiments/E031_spann-segment-submit/README.md)、[E032](../../experiments/E032_ocp-bank-submit/README.md)、[E033](../../experiments/E033_spann-refresh/README.md)、[E034](../../experiments/E034_bounded-page-reuse/README.md)、[E035](../../experiments/E035_refresh-slicing/README.md) | 各实验保留自己的脚本、配置和完成状态。GPU 地址和载荷可作为新实验的输入或对照 | 等效读单元数不能当作物理 bank 数，页 QD 不能当作每通道 MOCS。旧 QPS、P99 和优化排名不能转入详细模型 |

复查历史数字时先确认数据集、轨迹顺序、时钟版本与 GPU 计时边界。参考[降级前的量化复盘](../../docs/research/hbf-accuracy-20261223/README.md)。若要对某个优化作新的 HBF 性能判断，须把对应的请求、依赖和完成反馈接入详细协议模型后重新验证。
