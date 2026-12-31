# T057 独立复核交接

验证者 verify_sw，基线 c58dd196480cca6343c08d92487a59fa3953a584，Python 3.12.3、NumPy 2.4.3、g++ 13.3.0，Ubuntu。工作时间 2026-12-16 UTC 22:22 至 22:38。仅使用 CPU、独立锁和最多两个线程，未执行 GPU 测试或修改原始结果。交付范围为本文件和 [verification](verification/)。

[已签署复核](verification/review.md) 支持 H028 和 H029。首轮 B64/W2 整页 1,109.52 GB/s、32,629 QPS，连续范围 1,159.82 GB/s、34,108 QPS。两遍固定有序答案分别命中 9,735 / 10,240。13 项运行的归档和哈希检查通过。只对 H200 + HBF 模拟给出结论，真实在线路由诊断使用另一组答案，详见复核的适用范围。

## 复现命令

从仓库根目录运行。以下验证调用均已分别通过，最终 Python 退出码为 0。CSV 为验证者自己的推导结果，复查时可将两处重定向改为标准输出。逐页抽查总量与样本键在复核报告及下列命令中。构建的 CPU 共享库位于验证目录的临时子目录，完成后自动回收。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
E=experiments/E021_software-feed
VV=$E/verification
review_py() { flock /tmp/anns-hbf-e021-verify.lock nice -n 12 .venv/bin/python -B "$@"; }
review_py $VV/fixed.py >$VV/limits.csv
review_py $VV/ledger.py
review_py $VV/clock_check.py
review_py $VV/schedule.py
review_py $VV/gpu_check.py smoke-001 gpu-001 profile-001
review_py $VV/gpu_check.py gpu-002 profile-002
review_py $VV/reprice.py
review_py $VV/reprice.py gpu-002 profile-002
review_py $VV/roofs.py >$VV/roofs.csv
review_py $VV/grid.py main-001 best paired_full_2048_2_2_0_0 graph_span_1024_3_2_0_0 graph_full_1536_2_2_0_0
review_py $VV/grid.py confirm-001 best
review_py $VV/grid.py stress-001 graph_full_2048_2_2_300_0 graph_span_2048_2_2_400_0 graph_span_2048_2_2_50_10
review_py $VV/grid.py window-001 graph_full_2048_2_3_0_0 graph_span_2048_2_3_0_0
review_py $VV/anchors.py
review_py $VV/live.py
review_py $VV/live_replay.py online-replay-001
review_py $VV/bank.py
review_py $VV/provenance.py
```

## 异常与恢复

- smoke-001 的 SQ 将掩码置于完成数量字段。正式实验前修复并接入 E011 的按批完成检查。smoke 用于冒烟检查，未作标定。gpu-001 和 profile-001 结果已完整落盘，退出码均为 0，退出阶段有解释器异常钩子提示。第二轮 gpu-002、profile-002 调整对象清理，计时与质量结论复现。online-001 在结果落盘后析构二次关闭文件，退出码 0，另存旧源码并修正。复核对保存的答案、页与引用做了独立检查。旧代码均在 [快照](configs/versions/)。
- 验证脚本开发期间，最初的绝对无交叠断言、归档行号索引和所有列逐位相等断言各自失败。已分别按 CUPTI 微小重叠、有序批标签、E020 独立列示的掩码费修正并复验。首次趁 window-001 尚未完成读取归档时，完整性断言按预期拒绝。完成后 grid.py 和 provenance.py 均通过。未改变实验账单或门槛。
- 没有未解决的验证阻塞。未来应在目标 GPU 上测完整服务时间和开放到达延迟，重点检验主机残差与 GPU 费用的可迁移性。当前主结论依赖投影，无法从本机前端原始墙钟单独推出。
