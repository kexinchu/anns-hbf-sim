# T023 · E012 交接

执行人 media_sweep，H014，F120–124，2026-12-16 UTC。只写 E012。仓库 c58dd196480cca6343c08d92487a59fa3953a584，单线程 CPU，i7-12650H，Python 3.12.3、NumPy 2.4.3、g++ 13.3.0，无网络和 GPU 调用。源和原始数据分别以 [run.json](results/replay-001/run.json)、[inputs.json](results/replay-001/raw/inputs.json) 为准。预登记 05:03 UTC。运行 05:06:42–05:07:54 UTC，20 个小型合成时序自检、下述命令均退出 0，未剔除正式批次。

```sh
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E012 replay-001
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B experiments/E012_bandwidth-prefetch/code/execute.py replay-001
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 12 .venv/bin/python -B experiments/E012_bandwidth-prefetch/analysis/summarize.py
env MPLCONFIGDIR=/tmp/anns-e012-plot OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 12 .venv/bin/python -B experiments/E012_bandwidth-prefetch/analysis/figure.py
```

重新执行前两步时必须另取运行 ID。保留了 [配置](configs/replay.json)、[事件内核](code/controller.cpp)、[时间线接口](code/pipeline.py)、[原始数据](results/replay-001/raw)、[分析](analysis)、[图](figures/replay-001.png)、[报告](README.md) 和 experiment.json。全目录约 338 MiB，主要为原始 int32 页序列。没有修改其他实验。

默认点单份升序 W1 到 W2 达 2,160 到 2,483 QPS，增幅 14.98%，P99 从 3.759 增至 5.126 ms。双缓冲使串行 GPU 时间线覆盖介质等待，QD 4,096 和 20,000 不需要两个批次同时发页。零代价 bank 分层只省 0.376 µs/批，理论上任意重排也最多省 2.46 µs/批。静态地址全部就绪时，默认 QD 的 bank 连发约 2.65 TB/s，无法当作服务吞吐。仅供固定 E009 文件地址与 GPU 时间下的模型判断。10 µs 窗口费和 bank 前端均为显式假设，实机收端费用另计。

协调者可在 E011 用 [replay](code/pipeline.py) 按 trace_index 正序代入 GPU 发布前段、含接收信用的整批占用时长和通知后段，保留窗口控制开销归属。E012 仅在链路传完后释放信用，不能替代接收反馈模型。下一项检查是将实测控制时间与真实工作区预算合并，再决定是否追求 W2。T027 已由 adaptive_budget [独立复核](verification/review.md) 限定通过。项目级索引和最终状态由协调者登记。
