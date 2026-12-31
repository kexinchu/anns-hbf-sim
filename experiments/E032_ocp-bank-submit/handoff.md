# E032 复现

从仓库根目录加载既有 RTX 4060 环境，使用新运行 ID。记录器在项目硬件锁内执行，每次保存实际命令、源码、环境、产物及哈希。常规 gpu 预约检查独占状态；本次两轮数据另使用标注同卡常驻进程的预约，同一轮整批与分段交错测量。

```bash
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
E=experiments/E032_ocp-bank-submit
P=.venv/bin/python
record() { "$P" -B "$E/code/record.py" "$@"; }
record repro-inputs cpu "$P" -B "$E/analysis/inputs.py"
record repro-bank cpu "$P" -B "$E/code/bank_test.py"
record repro-host cpu "$P" -u -B "$E/verification/host_scores.py" '{raw}'
record repro-scores gpu "$P" -u -B "$E/code/gpu.py" scores '{raw}'
record repro-gpu gpu "$P" -u -B "$E/code/gpu.py" timing '{raw}'
record repro-gpu-confirm gpu "$P" -u -B "$E/code/gpu.py" timing '{raw}' --reverse
for collection in gpu gpu-confirm; do
  record "repro-replay-$collection" cpu "$P" -u -B "$E/code/replay.py" \
    --gpu-raw "$E/results/repro-$collection/raw" --commands "$E/results/repro-scores/raw/commands.bin" --out '{raw}'
done
"$P" -B "$E/analysis/producer.py" "$E/results/repro-gpu/raw" "$E/results/repro-gpu-confirm/raw" "$E/analysis"
```

- [完整输入清单](configs/inputs.json)给出冻结路由、原始向量、地址与距离参考。85 GB 向量映像使用长度及 129 个等距页采样指纹，每个实际访问记录额外检查外部 ID。
- [Base Die 和时钟](handoff-replay.md)记录设备地址解码、bank 等待和关键路径归因。控制器的单独部件测试覆盖跨块冲突和跨 die 并行。
- [CPU 载荷检查](verification/host_scores.py)将现有冻结请求翻译为新地址格式，在原 FP16 数据上执行与 GPU warp 相同的 FMA 和树形归约。这条路径可在 GPU 不可用时独立验证两种发页粒度，使用 AVX2/FMA/F16C CPU。其生成的字流单独归档。


实际采集使用的功能验证模式为 `gpu-shared-check`，调用 `gpu.py scores '{raw}' --low-vram`。实测两轮分别采用 `gpu-shared-timing` 与 `gpu.py timing '{raw}' --co-resident`，第二轮增加 `--reverse`。占用本卡的其他进程持续存在，独占入场的 scores-001 留有失败收据。CPU 和 GPU 正确性回放都使用了操作系统只读预取。各运行的命令、环境和耗时以收据为准。[GPU 交接](handoff-gpu.md)

独立事件堆的命令、证据和审核结论见[复核记录](handoff-review.md)。下列命令可直接从本次归档重建分析。

```bash
"$P" -B "$E/analysis/producer.py" "$E/results/gpu-shared-001/raw" "$E/results/gpu-shared-confirm-001/raw" "$E/analysis"
"$P" -B "$E/analysis/summary.py" "$E/analysis"   "first=$E/results/replay-first-001/raw" "confirm=$E/results/replay-confirm-001/raw" "frozen=$E/results/replay-frozen-001/raw"
```

下一步在有目标设备数据时校准同 bank 并发、感测时间及开放到达的 P99，并在目标 GPU 独占窗口重测发页开销。
