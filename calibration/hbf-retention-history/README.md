# 已上电索引快照的保持年龄

对一份已装入 HBF 的索引，运行起点可以选在装盘完成时，也可以选在正常工作时间中。巡检时钟采用参考温度的等效 ps。OCP HBF v0.7.0 表 33 给出 85°C 上电保持 24 小时，第 11.5 节要求主机安排刷新，并在 interleaved 模式下避免同 die 读与刷新同时发令。超出额定保持时间后能否成功读取，仍取决于器件健康状态、ECC 和冗余。本实验声明源数据可读。[OCP 表 33](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=106) · [OCP §11.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118)

在 rolling_page_server 的 FTL 模式下，--retention lifetime-ps reference-mC activation-meV 选定保持策略。省略初始年龄选项时，所有块的起始年龄为零。--retention-from-program 保留串行装盘时每个块第一页实际编程成功的时刻，装盘过程按参考温度计龄，巡检从工作负载起点开始。--retention-history FILE 用于已有的上电快照，每行给出逻辑块首个 4 KiB 页号和块中最早写入页的参考等效年龄，两个字段为十进制非负整数。未列的块从零开始，稀疏块的第一页允许是已编程的填零页。两个选项互斥。指定年龄大于寿命的块立即具备巡检资格；复制和程序恢复仍通过正常主机与设备路径。--thermal-profile 可以单独运行封装温度和可选的 I/O 节流，也可以与上述保持策略一起运行。

三块安装测试把模拟寿命设为 5 ms。在新写快照下三块同时到期。保留实际编程时间后，依照 NAND 完成事件独立重建的到期时刻为 4.738974295、4.879657865 和 4.999999650 ms。以真实 24 h 作为时钟，在相同剩余 1 ms 等效年龄下，把一个 die 在工作负载起点从 85°C 调至 95°C，首次通知在 400,390,390 ps，另一 die 仍在 1,000,000,000 ps。温度加速使用配置的 1.04 eV。首次巡检距起点仅 1 ps 的边界、过期块首读等待映射发布、截止时间超期核算、无巡检时 Light 模式的线路事件和返回字节均已逐项检查。[测试和复算](../../tests/hbf_retention_history.py) · [计数与时刻](result.json)

在仓库根目录运行。

```sh
.venv/bin/python tests/hbf_retention_history.py build/hbf-ftl-audit/powered-index-build/rolling_page_server
```

**温度采样对节流的影响。** 一层节点、75°C 环境及 1 ms 热时间常数下，给一次实际 NAND 感测配置 +24 K 的瞬时升温。解析温度为 75 + 24 exp(−t/1 ms)，超过设置的 Severe 阈值 95°C 的时间为 182.322 µs。这是一个用于检验采样分辨率的激励。在 1 µs 采样下传感器检测到 Severe，紧随其后的缓存命中读耗时 871.729 µs。在 200 µs 采样下，如果脉冲刚过采样点，下一次观测只有 94.650°C，缓存命中读耗时 0.064375 µs；将同一脉冲移至下一采样点前约 1 µs，便重新检测到 Severe，缓存命中读耗时 996.729 µs。在这组对照中两次前台取数总共都只有一次物理感测。用采样曲线对标真机 CATTRIP 需要实际传感器的响应时间、滤波和阈值。[解析对照和复跑脚本](sensor_sampling.py) · [三组原始测量](sensor-sampling.json) · [OCP §9.2](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=107)
