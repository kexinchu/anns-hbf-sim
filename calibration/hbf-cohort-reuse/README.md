# 同时读者跨 FTL 代际的校验

在两条主机通道、每通道一个 die、四个前台帧与每 die 一个备用块的模型中，对三组有不同字节内容的逻辑块重复提交相互重叠的页内读。每组的两个通道都使用相同的 bank 编号。72 个标签按固定外部时间抵达，第 73 个标签读取所有 16 页的完整内容。工作集包括两个不同的已编程前缀长度。每次运行从新介质开始，逐条匹配标签、地址、大小、到达时刻与实际返回字节。[回归程序](../../tests/hbf_ftl_cohort_reuse.py) · [四组结果](result.json)

| 配置 | 提交迁移 | 前台／复制物理感测 | 在自身块迁移期间到达的请求 | 检出的错误返回 |
|---|---:|---:|---:|---:|
| 关闭刷新 | 0 | 112／0 | 0 | 0 |
| 需求感测阈值 2 | 102 | 208／239 | 62 | 0 |
| 物理阈值 5，预留复制余量 | 90 | 199／221 | 66 | 0 |
| 阈值 2，注入真实拷贝数据错误 | 102 | 208／239 | 62 | 1 |

每臂返回 208 个读片段，共 117,760 字节。两个刷新配置中，同一个物理槽位曾先后属于三个不同逻辑块。按 RESERVE/COMMIT 独立重建权属与代际，每一个前台发行均在该 die 的迁移窗口之外，所有迁移中到达的相应读均在提交后完成。对 19,313／17,804 次 cache hit 检查相应物理页在最近擦除或编程之后已经完成过填充。此检查给出缓存命中的必要条件；完整 FIFO 替换或 pin 轨迹需要另行验证。负对照通过服务内已有故障注入把第 0 页拷贝的首个 64 字节清零。最终全页读取准确检出该扇区，其余字节及物理事件计数均保持一致。合成测试覆盖排队、正常提交和备用块多代复用，不能外推掉电持久性、任意并发时序或实际器件故障率。

工作目录为仓库根目录。两个实验均使用同一固定的 Release 程序，SHA‑256 为 `8e5d6a973c53f0809fe627238bd82d7d77e9649d2a006ab494dec3f9076d05b1`。仅依赖 Python 标准库。

```sh
SERVER=build/hbf-ftl-audit/rolling_page_server-wordline-app
python3 -B tests/hbf_ftl_cohort_reuse.py "$SERVER" --result /tmp/hbf-cohort-check.json
python3 -B calibration/hbf-cohort-reuse/service_bounds.py "$SERVER" /tmp/hbf-service-check.json
cmp /tmp/hbf-cohort-check.json calibration/hbf-cohort-reuse/result.json
cmp /tmp/hbf-service-check.json calibration/hbf-cohort-reuse/service-bounds.json
```

## 速度档、实际通道与暂存控制器

OCP v0.7 表 2 给出 SG3 整栈 16 模块的接口计算，4096 GB/s raw × 75% = 3072 GB/s effective。表 4 报 SG1/SG3 最大用户带宽 384/3072 GB/s。§5.1.2.1、§5.1.2.3 的单模块 raw 为 64/256 GB/s，system 为 48/188 GB/s。模拟器采用后一组，因此 SG3 16 模块的配置合计是 3008 GB/s。以下使用十进制 GB/s 与本次启用的通道数。[OCP 表 2、4](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=16) · [OCP §5.1.2](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=29)

每次运行读取 512 个不同且连续条带化的冷页，逐页核对实际返回的全部 2,097,152 字节。512 次物理感测、512 次 4096 字节核心传输，没有缓存复用带来的跨页节省。关闭维护；每主机通道一个 die、16 个 bank、一条 16 GB/s 的 core 链路。每页感测 2.72 µs，核心传输 0.256 µs，主机拆成 64 字节响应。计时自 READY 至最后一个页面通过 HBM 暂存并可返回，单位为模拟皮秒。初始化与真实主机执行时间均在窗口外。[运行和计算程序](service_bounds.py) · [逐项上界与实测结果](service-bounds.json)

HBM 暂存有一个比总线针脚速率更紧的上界。配置有 16 个 pseudo-channel，每个每次传 32 字节。在线调度器要等上一笔完成才能在同一 pseudo-channel 发行下一笔。0.625 ns 指令时钟下，写 CAS 10 ns、读 CAS 14.375 ns（14 ns 向上取整），每次 burst 另占 1.25 ns。一个有效 32 字节片段要写一次再读一次，哪怕所有操作都命中已开行且立即发出，整暂存路径也至多 16×32/(11.25+15.625) = 19.051 GB/s。该值是当前在线控制器的模型上界。单纯按 HBM 针脚计算会得 409.6 GB/s 的读写共享带宽，忽略单 outstanding 规则。[在线调度器](../../src/online_hbm.hpp) · [控制器配置](../../vendor/HBXim/src/physical/hbm/hbm_device.hpp) · [列命令和完成时序](../../vendor/HBXim/src/physical/hbm/hbm_device.cpp)

| 速度档 | 主机通道 | 帧数 | 返回有效数据 GB/s | 每条核心链路忙碌时间占比 | 最紧的解析上界 GB/s |
|---|---:|---:|---:|---:|---|
| SG1 | 2 | 1 | 1.247 | 3.90% | 帧并发 1.376 |
| SG1 | 2 | 8 | 9.883 | 30.88% | 帧并发 11.011 |
| SG1 | 2 | 64 | 18.144 | 56.70% | HBM 暂存 19.051 |
| SG1 | 1 | 64 | 15.639 | 97.74% | 核心链路 16.000 |
| SG3 | 2 | 1 | 1.272 | 3.97% | 帧并发 1.376 |
| SG3 | 2 | 8 | 10.077 | 31.49% | 帧并发 11.011 |
| SG3 | 2 | 64 | 18.168 | 56.77% | HBM 暂存 19.051 |
| SG3 | 1 | 64 | 15.646 | 97.79% | 核心链路 16.000 |
| SG1 | 8 | 128 | 17.124 | 13.38% | HBM 暂存 19.051 |
| SG3 | 16 | 8 | 10.051 | 3.93% | 帧并发 11.011 |
| SG3 | 16 | 128 | 17.195 | 6.72% | HBM 暂存 19.051 |

两条通道时，增加前台帧数比提高链路速度档更显著。单通道与 64 帧时，核心链路总共忙碌约 97.8%，靠近其 16 GB/s 配置上限。双通道与 64 帧时，核心忙碌率降至约 56.8%，交付可达暂存上界的约 95%。帧上界按每帧至少经历 2.72 µs 冷感测与 0.256 µs 核心传输计算；它没有计入暂存的额外每页延迟。

SG3 的最后两个测点显式启用 512 GiB 导出配置、16 个通道、每通道一个 die。CAPACITY 确认导出 549,755,813,888 字节，实际安装并访问的工作集为 2 MiB。相同的冷页流从 8 帧提高到 128 帧，交付从 10.051 升到 17.195 GB/s，后者达到暂存上界的 90.26%。每条独立的 16 GB/s 核心链路仅忙碌 6.72%。在 64 字节返回、整数 ps 服务计费下，模拟器的纯返回接口上界为 16×64,000/341 = 3002.933 GB/s；本次端到端值受模型暂存器与有限工作量约束。其余测点为显式单栈、2 GiB 应用窗口的局部配置，SG1 的 8 通道达到了该档的最大通道数。工作集按连续页均匀条带化，固定量有限，跨通道数或帧数比较会改变队列形状。该结果用于定位模拟器实现的瓶颈，不能据此校准真实器件带宽。

已有真实 LAION q0 的对照能检验这一口径是否适用于两条检索路径。按 16 通道、16 帧的已校验页字节除以每轮媒体等待之和，IVF 为 1,048,576 B／61.980060 µs = 16.918 GB/s，24 轮图为 7,929,856 B／521.178893 µs = 15.215 GB/s。降至 8 帧时分别为 9.704 和 9.347 GB/s。单查询样本的媒体阶段包含间断的搜索前沿，程序未将该比率解释为设备持续峰值。[已有完整通道与逐轮轨迹](../laion-stack-channels/README.md)

## 增加实际参与暂存的 HBM 堆栈

同一临时编译的程序在运行时把 HBXim 的 `HbmConfig::stacks` 设为 1 或 2，并记录每个伪通道实际收到的 burst 数和忙碌区间。保持 1 MiB 总暂存地址窗口、固定帧数、同一页图像、HBF 通道与速度档、每栈八个 HBM 通道、每通道两个伪通道及原时序。HBXim 原生地址映射按 256 B 交错到全部伪通道，并使用 stripe 哈希旋转。两个 HBM 堆栈在这里代表额外独立通道与不同的地址分布，不能据此估计仅更换物理堆栈数量而固定通道布局的收益。每次运行均核对两个方向的 131,072 个 32 B HBM burst、512 次冷页感测和所有 2 MiB 返回字节。[实际控制器地址解码](../../vendor/HBXim/src/physical/hbm/hbm_device.cpp) · [独立构建与差分程序](stage_intervention.py)

从同一工作树和已构建的 Release EventLab/HBXim 静态库运行。脚本在临时目录中编译带诊断的服务，结果包含编译器、源码、二进制和库的 SHA‑256。每个设置的单 HBM 栈对照必须逐字段复现原服务的测量，第二栈会把暂存路径的理想上限增至 38.102 GB/s。此干预只针对当前控制器和交错映射。单个伪通道始终只有一个在途 burst。

```sh
python3 -B calibration/hbf-cohort-reuse/stage_intervention.py /tmp/stage-intervention.json
```

| HBF 通道 × 帧数 | HBM 栈数 | 有效交付 GB/s | HBF 核心链路平均忙碌 | HBM 伪通道平均忙碌 | 每条伪通道实际 burst（最少–最多） |
|---|---:|---:|---:|---:|---:|
| 1 × 64 | 1 | 15.646 | 97.79% | 85.51% | 8192–8192 |
| 1 × 64 | 2 | 15.646 | 97.79% | 42.76% | 4096–4096 |
| 2 × 64 | 1 | 18.168 | 56.77% | 97.40% | 8192–8192 |
| 2 × 64 | 2 | 30.615 | 95.67% | 83.66% | 4096–4096 |
| 16 × 128 | 1 | 17.195 | 6.72% | 97.54% | 8192–8192 |
| 16 × 128 | 2 | 35.531 | 13.88% | 94.92% | 4096–4096 |

单 HBF 通道交付保持 15.646 GB/s，核心链路已忙碌 97.79%。两个 HBF 通道时，增加 HBM 并行度使交付从 18.168 升至 30.615 GB/s，两条核心链路平均忙碌 95.67%，此时它们的合计 32 GB/s 小于 38.102 GB/s 的暂存上限。完整 16 通道栈的同一批页由 17.195 升至 35.531 GB/s。此干预把三种配置分别区分为已有核心瓶颈、由暂存转为核心受限，以及仍对暂存并行度敏感。所有结果均为当前模拟器、固定读形状和时序参数下的有限批次观测。[六次运行的计数和哈希](stage-intervention.json)

## 正式 FTL 服务入口与合同

`rolling_page_server` 的 `--hbm-stacks 1|2` 现在选择正式在线暂存后端的堆栈数，默认 1。每栈 8 个通道、每通道 2 个伪通道、32 字节 burst 和 256 字节交错。两栈仍共用原有的 1 MiB 暂存地址窗口。这个开关只配置 HBM，HBF 的单栈与主机通道仍由各自的选项配置。归档保留早期干预编译时的源码快照，以便复算从临时实验到正式入口的对照。[服务程序](../../src/rolling_page_server.cpp) · [正式入口回归](../../tests/hbf_staging_stacks.py)

FTL 命令 `HBM-STAGE` 的前六项依次表示 HBM 栈数、每栈通道数、每通道伪通道数、burst 字节、交错字节、总暂存容量字节。随后为每个伪通道依次输出两个数，即已发行 burst 数与累计实际占忙 ps。伪通道按 stack、channel、local pseudo-channel 展平。发行数自工作负载起算，同时包括前台暂存及刷新复制。正在途中的 burst 只累计到当前模拟时刻。合同在同一笔传输开始和 5,000 ps 后各取一次快照，验证 elapsed 占忙精确变化，并校验一个 CECC 触发的真实复制、映射发布后的实际整页字节和前台、维护暂存的总 burst 数。

```sh
SERVER=build/hbf-ftl-audit/rolling_page_server-staging-f0146013
python3 -B tests/hbf_staging_stacks.py "$SERVER" --full-result /tmp/hbf-public-stacks.json
cmp /tmp/hbf-public-stacks.json calibration/hbf-cohort-reuse/production-stacks.json
```

正式 Release 的 SHA‑256 为 `f0146013d1106bddcbbc51ee9d1c0b2df721688d8c51621cf5d00cfd6dad421d`。六个设置中，全部 512 页的返回字节、首末完成时刻、每条核心链路占忙及平均排队、每条 HBM 伪通道的 burst 与占忙均通过核对，归档字段与临时干预逐项相等。[正式入口六组结果](production-stacks.json)

### Release 回归

CTest 的 `hbf_staging_stacks` 运行短合同，较长的六组逐项复算用上一节的 `--full-result`。下面是两种 Release 构型的仓库根目录命令。全部使用 CPU，CUDA 与 Faiss 的可选构建均关闭。OFF 构型显式禁用三种 EventLab 索引，使用原扫描路径作为实现对照。

```sh
INDEX_BUILD=build/hbf-ftl-audit/read-error-build
.venv/bin/cmake -S . -B "$INDEX_BUILD" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DANNS_FCFS_INDEX=ON -DANNS_DEVICE_INDEX=ON -DANNS_PAGE_INDEX=ON \
    -DANNS_CUDA_VALIDATION=OFF -DANNS_FAISS_CLOSURE=OFF
.venv/bin/cmake --build "$INDEX_BUILD" -j 5
.venv/bin/ctest --test-dir "$INDEX_BUILD" -j 4 --output-on-failure

SCAN_BUILD=build/hbf-ftl-audit/powered-scan-build
.venv/bin/cmake -S . -B "$SCAN_BUILD" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DANNS_FCFS_INDEX=OFF -DANNS_DEVICE_INDEX=OFF -DANNS_PAGE_INDEX=OFF \
    -DANNS_CUDA_VALIDATION=OFF -DANNS_FAISS_CLOSURE=OFF
.venv/bin/cmake --build "$SCAN_BUILD" --target rolling_page_server -j 4
.venv/bin/ctest --test-dir "$SCAN_BUILD" -j 3 --output-on-failure \
    -R '^hbf_(ftl_contract|ftl_cohort_reuse|staging_stacks|offered_queries|program_recovery|publication_barrier|read_health|read_error_recovery|wordline_refresh|retention_contract|retention_history|thermal_feedback_contract|thermal_wire_contract)$'
```

三索引 ON 的 Release 完整 CPU 套件 **138/138** 通过，墙钟 35.17 s。三索引 OFF 沙盒中，与 FTL、暂存、恢复、保留期及热行为有关的 **13/13** 通过，墙钟 11.41 s。两次均实际执行了新的 `hbf_staging_stacks`。时间是测试执行时间，页面服务带宽仍按模拟时钟计算。[完整 Release 结果](ctest-on.txt) · [三索引 OFF 子集](ctest-off.txt)
