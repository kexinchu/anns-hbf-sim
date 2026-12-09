# ANNS GPU–HBM–HBF validation scaffold

当前状态：独立协议子集差分 + 有限Core/在线HBM并发的CPU功能闭环；**不是完整 OCP 实现，不具备性能实验资格**。

- `src/anns_loop.cpp`：保留串行对照，并新增`anns_loop_concurrent`（有限Core + 在线HBM并发）。
- `src/protocol_probe.cpp`、`tests/protocol_diff.py`：独立参考机与逐命令差分。
- `src/online_hbm.hpp`、`src/resource_contract.cpp`：有界burst并发与解析/争用/缓存测试。
- `scripts/prepare_eventlab.py`：固定vendor之上的显式构建overlay。
- [本轮实现与规范覆盖](docs/protocol-and-resources.md)（包含尚未解决的阻断项）。
- `src/{hbm_contract,ocp_profile_contract}.cpp`：解析式/配置契约检查。
- `verify.py`、`tests/run_fresh.py`：独立Python参考答案、事件校验、负向测试及对照；每次使用新证据目录。
- `pins.json`、`bootstrap.py`：四个审计上游的固定commit；`vendor/`保持原样，不提交第三方副本。
- [复验与对照结果](docs/revalidation.md)、[规范及审稿验收](docs/ocp-review.md)、[详细代码选型审计](docs/initial-audit.md)。初始审计记录的是整理前状态，其复现入口以本文件为准。
- `results/`保存初始证据，新的运行位于构建目录`validation/`，不要覆盖旧结果。

## 复现

需要C++20、CMake>=3.20和Python3。bootstrap需要网络；构建及测试不需要GPU。

```sh
python3 bootstrap.py
cmake -S . -B build-reviewed -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON
cmake --build build-reviewed -j 4
ctest --test-dir build-reviewed --output-on-failure
```

`anns_closed_loop`和`anns_concurrent`分别运行五组同答案对照：默认、单staging槽、慢介质、慢消费者、晚生产者；另外注入提前消费、坏字节、错误地址，并破坏两种事件轨迹。报告中的时间仅为未校准模拟时间。

单独执行：`python3 verify.py --binary build-reviewed/anns_loop --out results/NEW_UNIQUE_RUN`；已存在输出目录会拒绝。禁止Python `-O`跳过断言。

上游回归单独构建，避免把捐赠项目的测试开关强制写入父工程缓存：

```sh
cmake -S vendor/EventLab -B build-eventlab -DBUILD_TESTING=ON -DHBF_EVENTLAB_EXPERIMENT_TESTS=OFF -DCMAKE_BUILD_TYPE=Debug
cmake --build build-eventlab -j 4
ctest --test-dir build-eventlab --output-on-failure
```

HBXim只编译复用的`hbm_device.cpp`及其`address_heatmap.cpp`依赖；其完整CLI依赖根工程provenance路径，不能直接add_subdirectory后构建all。干净构建暴露的原始失败保存在`build-reviewed-failed.log`，未修改上游源码。

## 对比边界

| 底座 | 复用 | 当前不采用/待补齐 |
|---|---|---|
| EventLab + overlay | 在线HBF；有限共享Core链路 | 独立Die端口、完整协议、校准 |
| HBXim + OnlineHbm | 单burst时序；有界PC并发 | PC内bank级MLP/FR-FCFS、GPU接入与校准 |
| FlashLab | 后续聚合模型对照候选 | 与命令级HBM粒度不同，尚未执行同语义差分 |
| SlugLab | 后续真实GPU注入候选 | 本机未运行CUDA；注入开销、实际迁移需独立量测 |

本轮不恢复BIGANN性能实验，也不将模型配置推断写成真实硬件结论。
