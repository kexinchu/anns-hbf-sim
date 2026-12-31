# 热节流与 FlashLab 交叉重放

OCP HBF v0.7.0 表 34 规定正常、轻节流、重节流及关断。轻节流需降低功耗，规范允许厂商选择实现方式。严重状态拉高 CATTRIP，完成或出错返回已接受的在途请求，此后暂停普通 I/O 并停止发放 credit；表注允许维护命令。在图 36 的降温方向，温度回到 LTT 时退出严重状态，回到 RTT 时退出轻节流。极端持续升温会令主机观察到链路故障。阈值寄存器支持配置，此处取 RTT/LTT/STT 为 80/85/95°C、关断 105°C，均沿用 FlashLab 的研究设定。[OCP §9.2](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=106) · [FlashLab 固定版本的控制器](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/src/host/hbf_controller.cpp)

## 相同读序列、相同热输入

两个可执行程序各自从 79°C 启动，依赖顺序读取四个不同的 4 KiB 页。所有页落在同一个热节点。每次冷读释放 262,144 pJ，零背景热源，热阻为 10,000 K/W。四组仅改变热容，依次为每 K 升温所需 10,000、70、15、9 nJ。该热阻和热容是人为的应力条件，用来使四次读取覆盖全部状态。FlashLab 施加 0.0006 W 轻节流功率预算。开启门控的 rolling server 配置为每个 4 KiB 页间隔至少 436.906667 µs，即此访问的能量除以功率，传感器每 100 ns 采样。内部拓扑、命令提交位置、完成时刻定义与热反馈方式仍因引擎而异。

| 应力条件 | FlashLab 四页完成 µs | rolling 门控关闭 µs | rolling 门控开启 µs | 开启后相对 FlashLab |
|---|---:|---:|---:|---:|
| 正常 | 18.023 | 18.275 | 18.275 | +1.39% |
| 轻节流 | 882.829 | 18.275 | 882.958 | +0.015% |
| 重节流及恢复 | 1471.194 | 18.275 | 1307.578 | −11.12% |
| 关断 | 返回关断错误 | 18.275 | 返回关断错误 | 两者均未完成请求 |

门控关闭时，重节流组在第一条读取完成后已经测到 95.96°C，仍完成后续三个新请求。开启门控后，第一次严重状态在 0.1 µs 检出，160.4 µs 退出。在轻节流下仍要等待页间隔，直到 429.2 µs 恢复正常才发第二条。FlashLab 则把轻状态下单次操作的能量预算占用纳入该操作完成时间，严重恢复按连续 RC 交叉计时。因此两个模型的总时长在重节流组仍有差异。冷却 5 ms 后，两个模型均恢复正常，保留严重热事件的粘性记录。关断组中，FlashLab 在 108.13°C 报错，rolling 在第一个超过关断阈值的样点报告在途 I/O 链路故障。[逐请求结果](result-gated.json)

作为原实现的独立复核，运行其 Example 07 的 16,384 次并发冷读。关闭热反馈、5.5 W 轻节流及 16.5 W 受压重节流分别得到 1012.7、336.1、453.5 GB/s。重节流组四个堆栈共记录 652 次触发、16,284 次介质操作等待。该例在重节流组缩小热容以压缩观测时间。[作者原例](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/examples/07_thermal_throttling.py)

已有真实 LAION 查询也曾进入这些温区。35 ms 提前量的 `upper_power` 双层实验在查询开始测得 87/95°C，IVF 结束测得 87.259/95.727°C，图搜索结束测得 87.272/95.808°C。其原始服务时间包含温度对保持年龄的影响，当时未启用热准入。以上热预算、等待时间及带宽支持跨模型机制验证；HBF 硅片预测误差仍待实测。

## 复算

从仓库根目录运行。归档保存两次运行的可执行 SHA-256。第一份 JSON 记录新门控实现前的测量，第二份包含同一对照及开启门控后的测量。

```sh
donor=build/hbf-ftl-audit/external-reference/HBFSim-8ab183cc511770649c084eb58b048aabfc60afbc
python3 calibration/thermal-throttle-external-v1/replay.py "$donor" \
  build/hbf-ftl-audit/rolling_page_server-headroom-dcac3853 \
  build/hbf-ftl-audit/thermal-throttle-comparison.json \
  --gated-server build/hbf-ftl-audit/rolling_page_server-thermal-admission-a1c1ba3f
python3 "$donor/examples/07_thermal_throttling.py" --pages 16384 --out build/hbf-ftl-audit/thermal-example-repeat
```

重建时可对未指定 `--thermal-io` 的当前可执行程序运行第一种模式，并将同一可执行程序传为 `--gated-server`。独立页面契约覆盖恒温、维护拷贝、读缓存命中、冷却和超时在同一 ps 的优先顺序，以及无排队请求时外部热源引起的关断。[页面级契约](../../tests/hbf_thermal_io_contract.py)
