# T080 · E027 独立复核交接

2026-12-17 UTC，audit27。工作树版本 c58dd196480cca6343c08d92487a59fa3953a584，使用当前实际文件及存档指纹。仅写本交接及 [verification](verification/review.md) 目录，未改动正式数据和项目元数据。CPU 两线程以内，锁 /tmp/anns-e027-review.lock，未使用 GPU 或网络。初次重放使用 independent.py --save 写入 [独立时钟摘要](verification/independent.npz)，正式检查、账单验证和分析复算均退出 0。没有失败记录或阻塞。

从仓库根目录执行下列只读复查命令。临时编译目录用完自动释放。

```bash
V=experiments/E027_bandwidth-accounting/verification
verify_bandwidth_accounting() {
    flock /tmp/anns-e027-review.lock env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -uB "$V/$1.py" "${@:2}"
}
verify_bandwidth_accounting independent
verify_bandwidth_accounting compare replay-001
verify_bandwidth_accounting tables
```

[原始路径和连续供页](verification/independent.py)与[独立事件核](verification/independent.cpp)对照历史 E020 的验证堆。[诊断和费率](verification/compare.py)逐项对照 E022 标定和 E027 实际输出。[目标分解](verification/tables.py)独立复算三张表。[复核结论](verification/review.md)列出条件和限制。若后续改变页序或并发模型，应重新记录在途请求积分、每个读单元开始感测的时间与实际 GPU 服务费，不能沿用本轮固定的平均驻留。
