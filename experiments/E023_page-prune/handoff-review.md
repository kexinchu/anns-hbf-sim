# T065 · E023 独立验证交接

2026-12-17 UTC，check_prune。基础提交 `c58dd196480cca6343c08d92487a59fa3953a584`。结论为条件通过。H031、H032 在本工作负载上均未获支持。结果、证据和限定条件见[签署报告](verification/review.md)。

## 变更和输入

仅新增本文件及 `verification/` 下的参考距离、阈值、下界、时钟、价格、汇总与来源核查代码、压缩的离线参考结果、逐段计数及报告。未改写运行档案、实验元数据或 PROJECT。输入来自 E023 的 index-003、gpu-001、sim-001，历史 E004 物理布局、E016 冻结查询页、E020 独立堆时钟、E021 有序头键和 E022 并行分段账单。源数据库使用 LAION 30M FP16，倒排列举使用 SPANN p35。调用的 C++ 只含验证侧代码，临时编译目录置于本工作区内。

CPU 环境为 Python 3.12.3、NumPy 2.4.3、g++ 13.3.0，x86-64 支持 AVX2、FMA、F16C。全程无 GPU、无网络，数值库单线程，逐页重放最多两线程。锁为 `/tmp/anns-e023-verify.lock`。验证目录约 5.3 MiB。T065 于 01:44 UTC 分配，02:03 UTC 完成。

## 命令

在仓库根目录执行。各成功检查退出码均为 0，脚本的断言需保持启用。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
V=experiments/E023_page-prune/verification
P=.venv/bin/python
flock /tmp/anns-e023-verify.lock nice -n 10 "$P" -B "$V/provenance.py"
flock /tmp/anns-e023-verify.lock nice -n 10 "$P" -B "$V/check_masks.py" index-003 gpu-001
flock /tmp/anns-e023-verify.lock nice -n 10 "$P" -B "$V/metrics.py" gpu-001 sim-001 all
flock /tmp/anns-e023-verify.lock nice -n 10 "$P" -B "$V/tables.py"
```

生成离线参考时执行下列两条命令，各退出 0。仅在两个目标产物都不存在的独立副本中使用，两条命令均以独占创建写入，拒绝覆盖。现有归档若需从 30M 源库完整复算，可运行第一条并去掉最后的输出路径实参，改为只读逐数组比较。完整 CPU 距离计算已顺序读取源库一遍，避免与 GPU 装载镜像争用。

```bash
flock /tmp/anns-e023-verify.lock nice -n 10 "$P" -B "$V/ref.py" "$V/oracle.npz"
flock /tmp/anns-e023-verify.lock nice -n 10 "$P" -B "$V/check_masks.py" index-003
```

离线参考仅保留有序键、头距离和精确阈值的通过位图，不进入在线路径。`oracle.npz` 的 SHA-256 为 `607c7dab7d412f804036b2e17d5bfbf9d5aa97770ab9209c6e49823b60520973`，`counts.csv` 为 `32e18f4a5dfe38857112a728013a29e59978234344b237f168c20c2b83680db2`。逐段计数覆盖实际五组、同一近似界配最终阈值两组、已知真实距离配三种阈值三组。后五组仅用于诊断。

## 异常和后续

- 首次来源核查在 GPU 装载期间主动中断，Python 报 KeyboardInterrupt。命令串末尾执行日期读取，不能把外层的返回值 0 当成测试通过。按照协调者指示，改为查验 30m.f16 的元数据与构建期摘要，不重复读取 30 GB 做独立 SHA，随后完整来源核查通过。85 GB 镜像仅核验尺寸和修改时间。两次索引构建失败归档在 index-001、index-002，未进入任何在线计费。
- 正式全量核查之前还运行过五条记录的来源检查、smoke-001 首批逐位比对和 `metrics.py gpu-001 sim-001 both`，均成功。最终 `all` 覆盖全部 29 个点与 897,292,110 次发页。来源核查覆盖验证时已归档的六次运行。
- 若后续研究继续，优先要求新下界在相同预算下提高可排除比例并减少在线每行判断成本。坚持用真实有序答案、逐页联合掩码及反馈因果时序复查，新增硬件、查询或到达模型需重新标定。
