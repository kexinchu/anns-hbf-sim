# T054 · 回传与精排交接

2026-12-16 UTC，基线 c58dd196480cca6343c08d92487a59fa3953a584。工作区含未提交的既有项目、构建数据和依赖，按 run.json 中的文件哈希复原。只改 E020、T051–054 和 PROJECT.md。GPU 排他锁为 build/laion-ivf/scale/data/30m.gpu.lock，CPU 重放锁为 /tmp/anns-hbf-e020-cpu.lock。单次最多两个 CPU 工作线程。两次本机 CUDA 运行合计约 9 分 44 秒，含准备及正确性检查，少于 0.5 GPU 小时。CUDA 12.9、CuPy 13.6.0、NumPy 2.5.5。GPU 端功能验证峰值 6,253,903,872 B，单独的模拟容量按各数据路径计算。

[结果和解释](README.md) · [硬件依据](hardware.md) · [汇总](analysis/selection.csv) · [完整网格](analysis/sweep.csv) · [主图](figures/paths.png) · [独立验证](verification/review.md)

## 任务与复现

T051 [物理控制器及差分](handoff-media.md)，T052 [逐行掩码、向量归属与流量](handoff-work.md)，T053 [独立复算](handoff-review.md)。T054 负责锁、CUDA、逐页闭环、派发与联合压力、归档和项目记录。以下是归档调用，均在仓库根目录经 code/reserve.sh 执行，命令表第一列为当时的 ID，第二列为其后的原样参数。要重放一行，先运行下方示例，用新 ID 和对应参数。替换上游运行时也须更新依赖 ID。

| 归档与元数据 | 参数 | 退出码与说明 |
|---|---|---|
| [owners-001](results/owners-001/run.json) | `owners` | 0，生成 32 批掩码与查询归属 |
| [order-001](results/order-001/run.json) | `order owners-001` | 0，隔离页序和时间 |
| [gpu-001](results/gpu-001/run.json) | `gpu owners-001 order-001` | 0，作废热数据计时，留存故障证据 |
| [gpu-002](results/gpu-002/run.json) | `gpu owners-001 order-001` | 0，正式标定与答案验证 |
| [bounds-001](results/bounds-001/run.json) | `sim owners-001 bounds` | 0，3 行免掩码费用对照 |
| [port-001](results/port-001/run.json) | `port owners-001` | 0，25 行端口 |
| [primary-001](results/primary-001/run.json) | `sim owners-001 primary gpu-002` | 0，31 行主网格 |
| [detail-001](results/detail-001/run.json) | `sim owners-001 detail gpu-002 primary-001` | 0，62 行对照与细扫 |
| [fee-001](results/fee-001/run.json) | `fee owners-001 primary-001` | 0，16 行剩余派发费 |
| [joint-001](results/joint-001/run.json) | `joint owners-001 primary-001 detail-001` | 0，20 行组合压力及原点 |

```sh
set -e
rid="primary-$(date -u +%Y%m%d%H%M%S)"
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E020 "$rid"
bash experiments/E020_return-path/code/reserve.sh "$rid" sim owners-001 primary gpu-002
```

历史版本按字节哈希保存在 [configs/versions](configs/versions)。首次热代理读取无效行，正式版本在填洞前提取有限工作集。所有推断只用 gpu-002。原控制器增加可选读出耗时、直通模拟器增加可选派发工作，分别以零增量复现旧行为。独立复核曾修复自身整页分支的空指针问题，未更改实验时序。未替换任何 raw 结果。

## 判定与后续

H026、H027 均未达到阈值。优先测连续范围落位和同评分器读写重叠，随后测常驻消费者真实派发余量。组合压力下独立 0.7× 评分器和 48 MiB 片上容量可达 1,104.6 GB/s。这是带额外算力的设计点，缺少目标 GPU、HBF 接口、面积和功耗实测。调优与分析均基于同一组查询。不要用向量逻辑字节代替物理 HBM 事务或将额外评分器计入现有 H200 资源。
