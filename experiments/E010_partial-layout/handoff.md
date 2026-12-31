# T021 · E010 交接

实施者 adaptive_budget，仅在本目录写入。仓库 c58dd196480cca6343c08d92487a59fa3953a584，Python 3.12.3、NumPy 2.4.3、g++ 13.3、Intel i7-12650H，nice 15 单线程，目录占用约 231 MiB。GPU 由 E011 负责。

[README](README.md) 的三个复现命令分别建立 partial-001，执行 code/run.py 和 analysis/compare.py，均退出 0。脚本和输入版本见 [run.json](results/partial-001/run.json) 与 [清单](results/partial-001/raw/manifest.json)。运行输出包括 [静态计划](results/partial-001/raw/plans.npz)、[逐批真实地址](results/partial-001/raw/addresses.z)、[每批地址索引与模拟等待](results/partial-001/raw/replay.npz)。原始档未修改。结构校验退出 0。

F100–102 是同一批真实地址和模拟器的推导。H011 成立，增加 10% 完整向量槽使平均每查询减少 1,817.23 页或 10.97%，优于两个等容量前缀对照。默认 QD 20,000 每批仅省 17.49 µs，14 个批号等待反升。GPU 成本固定时组合吞吐约增 0.95%，不可称为设备实测。

T026 请独立检查静态布局、全部逻辑归属 ID、512 批原始地址与三档等待，记录限定结论后再更新验证状态。命令均从仓库根目录执行。

```sh
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py validate . --experiment E010
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py validate . --experiment E010 --strict
```
