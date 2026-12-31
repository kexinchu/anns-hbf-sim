# T226 独立审核与复算

审查对象是 [E061 冻结方案](../configs/protocol.md)、[原生微轨迹](../results/micro-001/run.json)及[完整矩阵](../results/matrix-001/run.json)。审核使用归档文件及 E039 的上游 GPU 命令和原始回执。仅执行小型合成功能探针，不另跑 ANNS 性能模拟。

## 复现

从仓库根目录运行。要求 Python 3.11 及以上、NumPy、GNU nm。需要原始 E039 采集路径 `/data/anns-hbf-e039-order/order-clock-001/list_gemm` 及其指向的命令。使用 `-B` 避免改动历史目录，需启用 assert。第六条执行额外边界测试，输出目录必须全新。

```bash
export OPENBLAS_NUM_THREADS=1
E=experiments/E061_nand-mqsim
V=$E/verification
python3 -B "$V/ledger_review.py"
python3 -B "$V/archive_review.py" "$E/results/micro-001" "$E/results/matrix-001" "$E/implementation/events-002"
python3 -B "$V/native_review.py" "$E/results/micro-001/raw/comparison"
python3 -B "$V/negative_review.py" "$E/results/matrix-001"
python3 -B "$V/matrix_review.py" "$E/results/matrix-001"
python3 -B "$V/boundary_review.py" "$E/results/matrix-001" "$(mktemp -d)/probes"
```

## 核验层次

- [旧基线复算](ledger_review.py)从 E039 的 `production.npz` 重建两遍普通列表顺序、目的页和代次。门铃与 ACK 部分复用已固定指纹的 [E039 独立核验函数](../../E039_gpu-ftl-sg3/verification/ledger.py)，其他部分在此从原始账本复算。历史 9,742/10,240 命中沿用已审计计分数据，没有重新执行 GPU 评分。
- [归档](archive_review.py)检查原生运行文件哈希、生产二进制一致性、链接符号和 SK 事件示例。[原生核验](native_review.py)先根据每个请求的到达时刻和物理页重新确定组成员，再检查预设分组以及两端结果。读写擦另用可变介质小实验，未加入只读主实验。
- [边界核验](boundary_review.py)覆盖 32 路满组、地址上界、先到先发、同刻命中和六种仲裁设置。[十个反例](negative_review.py)在内存和临时目录注入错误，确保审核能发现时钟、费用、媒体统计、ACK 和可见时刻异常。
- [矩阵复核](matrix_review.py)检查原始清单和所有回执，核算全部 SQ、ACK、资源和时钟。每一遍按整数比较 39k、38k 和平均时延。合并值使用总查询量除以总时间。两遍重放相同查询，计价不同。

文件名中的 `-001` 对应本轮审核。早期 [partial-001.json](partial-001.json) 是矩阵运行期间的六窗口快照。[baseline-001.json](baseline-001.json) 为最初的旧基线核验，后续在复算脚本增加了 38k 标记。[边界轨迹](boundary-001/)与[摘要](boundary-001.json)、[十个反例](negative-001.json)、[归档复核](archive-001.json)、[原生复核](native-001.json)保留供交叉检查。

最终以[完整矩阵复算](matrix-001.json)和[独立终审](review.md)为准。完成后运行 `python3 -B "$V/tables_review.py"` 可复核分析表与独立账本的一致性，详见[表格核验](tables-001.json)。
