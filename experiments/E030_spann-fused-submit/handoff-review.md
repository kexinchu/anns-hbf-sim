# T100 独立交接

审查结论和方法见[正式报告](verification/review.md)。核验脚本及产物位于 [verification](verification)。协调者持有实验 CPU 锁并执行了两项全量复核，两者和正常路由检查均完成。无新增 GPU 测量。先前读取 E025 分段计数时曾将存储的交错批次顺序当作批号顺序，导致审查脚本首次比对失败。按显式批号和段号排序后，四个正式回放和独立事件堆均通过。原始数据未动。

```sh
exp=experiments/E030_spann-fused-submit
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -B "$exp/verification/contracts.py"
flock /tmp/anns-hbf-e030-cpu.lock .venv/bin/python -B "$exp/verification/verify_gpu.py" --source "$exp/results/gpu-001/raw" "$exp/results/confirm-001/raw"
.venv/bin/python -B "$exp/verification/verify_replay.py" "$exp/results/replay-fused-001/raw" "$exp/results/replay-indexed-001/raw" "$exp/results/confirm-fused-001/raw" "$exp/results/confirm-indexed-001/raw"
flock /tmp/anns-hbf-e030-cpu.lock .venv/bin/python -B "$exp/verification/verify_replay.py" --heap "$exp/results/confirm-indexed-001/raw"
```

CPU 契约和原始锚见 [prior.json](verification/prior.json)。四组收费及指标见 [clock-metrics.json](verification/clock-metrics.json)。正式 GPU 产物与源数据字节抽验见[数据收据](results/verify-gpu-001/run.json)，独立页事件时钟见[时钟收据](results/verify-clock-001/run.json)。E030 的有序答案证据由冻结的 E023/E025 真评分与本次相同页/槽/范围接口结合得到。真实设备端到端仍待验证。

追加核验 scores-001 的四条真实查询、每臂 99,047 个距离和有序真值，以及 free-builder-001 饱和抵扣的 32 张账单。运行 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B experiments/E030_spann-fused-submit/verification/diagnostics.py`，退出 0。详见[附加复算输出](verification/diagnostics.json)。
