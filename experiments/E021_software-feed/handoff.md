# T058 · E021 纯软件供页交接

协调者完成。工作区基线 c58dd196480cca6343c08d92487a59fa3953a584，实际源码以各 run.json 的哈希、[版本快照](configs/versions/)和当前 [code](code/) 为准。运行日期 2026-12-16 UTC。见[结论与限制](README.md)、[两轮配对](analysis/anchors.csv)、[全表](analysis/sweep.csv)和[独立复核](verification/review.md)。

## 交付和判断

- T055 重建原时间预算与实时头集合，见[前端交接](handoff-front.md)。T056 完成逐页时钟及按 bank 轮转对照，见[服务交接](handoff-service.md)。T057 独立核查 13 次运行、124 行主网格及 16 行附加点，见[验证交接](handoff-review.md)。T058 汇总 F220–229，负责计时、回放、GPU 正确性、图表、元数据及项目总表。
- H028、H029 在固定 SPANN p35 轨迹下成立。7 GiB，B64/W2，两组各 2 GiB，GPU 直接产出提交队列。整页 1,109.5 GB/s，连续范围 1,159.8 GB/s，均值 3.837 / 3.660 ms，召回 95.06836%。第二轮分别 1,119.4 / 1,171.8 GB/s。没有使用直通或独立评分器。范围方案依赖既有单命令子范围读取语义。
- 只对实测 RTX 4060 Laptop 前端及归档 GPU 精排作硬件标定。投影不能视作 H200 或 HBF 实测。固定结果使用已知头进行后续工作，另收当前真实路由的成本。在线活跃头会变化，实际精排召回 95.14648%，仅作旁证。下一步是目标 GPU 一体标定和独立查询到达试验，重点验证每批多 300–400 µs 时的分界及真实排队。对同一检索量，先削减重复精排访存再考虑额外提交重排。

## 环境与预算

Python 3.12.3，g++ 13.3，RTX 4060 Laptop 8188 MiB，595.99.02，CUDA 12.9，CuPy 13.6.0，GPU 环境 NumPy 2.5.5。已有虚拟环境和图索引环境脚本解决系统 NVML 版本不匹配。未安装新依赖。GPU 在 build/laion-ivf/scale/data/30m.gpu.lock 下独占，七段运行累计 431.73 s，低于 0.5 GPU 小时。CPU 采集持 /tmp/anns-hbf-e021-cpu.lock，限制 BLAS 和 OMP 为单线程。总耗时低于 50 分钟。归档约 264 MiB，未改动 30M 数据和已有原始结果。

## 采集记录

下列 13 条为按开始时间排列的历史命令，退出码均为 0。每次先运行 `python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E021 NEW_ID` 创建待运行清单。重跑时为每条命令另取新 ID，依赖参数也指向相应的新 ID。启动器只允许空的 pending 目录。主分析默认读取归档 ID。若只复核现有数值，执行 README 的分析命令和 T057 的复核命令即可。

```sh
bash experiments/E021_software-feed/code/reserve.sh smoke-001 gpu smoke
bash experiments/E021_software-feed/code/reserve.sh gpu-001 gpu
bash experiments/E021_software-feed/code/reserve.sh profile-001 profile
bash experiments/E021_software-feed/code/reserve.sh gpu-002 gpu
bash experiments/E021_software-feed/code/reserve.sh profile-002 profile
bash experiments/E021_software-feed/code/reserve.sh online-001 gpu_quality gpu-001
bash experiments/E021_software-feed/code/reserve.sh main-001 sim gpu-001 profile-001 main
bash experiments/E021_software-feed/code/reserve.sh confirm-001 sim gpu-002 profile-002 confirm main-001
bash experiments/E021_software-feed/code/reserve.sh stress-001 sim gpu-001 profile-001 stress main-001
bash experiments/E021_software-feed/code/reserve.sh bank-001 gpu_bank
bash experiments/E021_software-feed/code/reserve.sh online-replay-001 online_replay online-001 gpu-001 gpu-002 main-001 confirm-001
bash experiments/E021_software-feed/code/reserve.sh bank-replay-001 bank_replay bank-001 main-001 confirm-001
bash experiments/E021_software-feed/code/reserve.sh window-001 sim gpu-001 profile-001 confirm main-001
```

## 异常与恢复

- smoke-001 为两批预检，旧描述符和驱动代码保存在版本快照内。正式组改为每页一条完成，核验真实槽与 epoch。预检退出有三次无栈异常钩子提示，gpu-001 与 profile-001 各有一次，均发生在校验和输出完成后，原因未确证。调整 Python 对象释放顺序后 gpu-002、profile-002 独立重测，退出干净。两轮均保留，未用较快轮替代首轮。
- online-001 在答案和页表落盘后报告一次文件重复关闭。归档首版 gpu_quality-first.py，现由析构独占关闭。未为退出清理修改重跑全量在线 I/O。独立核对了这轮答案、页地址、掩码和引用。未把在线结果并入固定召回主表。
- GPU 前端并未直接连接实物 HBF。未测过目标设备的前端速度、外部 DMA 可见性、开放到达率或凑批排队。计时核、非插桩中位数、逐页模型、派发及 HBM 争用项分开保留。
