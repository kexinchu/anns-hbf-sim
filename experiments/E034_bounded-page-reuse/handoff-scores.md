# T114　接收槽载荷与完整距离核验

E034 沿用 E032 已经由实际 GPU 产生的两列地址字、两遍冻结 LAION 30M 搜索、原 FP16 posting 映像以及 E032 的 AVX2/F16C/FMA 参考打分器。参考打分器保留 CUDA warp 的 FP32 累加树。CPU 核验的耗时只表示正确性测试的运行成本。

`code/scores.py` 先检查命中绑定文件和命令字的运行收据，再从每条稀疏绑定取出消费者、相邻上一批逻辑来源和实际执行 NAND 读取的根请求。每个命中要求只读页相同、根请求真正发过读、根请求的区间完整覆盖当前区间。链式复用沿逻辑父指针落回最初收取字节的根。单独的调度复核检查在途/驻留、时戳和释放顺序。

对每批实际请求，从 FP16 posting 载入原始向量、检查外部 ID，并分配返回槽。若某次返回会被后续命中，核验程序在生产者批次归档该返回的实际字节。连续读取范围若覆盖原生产者所选 posting 未使用的中间行，则当场从原始 30M FP16 语料按外部 ID 取该行。后续消费者仅能引用相应返回范围内的已保留字节，当前批新读指针仅供应未命中请求。未返回的行保持无效。不同调度收集轮共享输入，分别绑定、打分和验证。

`score_fixture.py` 的小例子故意让消费者自身源数据全为零。生产者实际返回的中间 FP16 行仍得到正确距离，未请求的行保持无效。这项测试在实轨迹恰好没有某类命中时也覆盖正命中数据路径。[测试收据](results/score-fixture-001/run.json)

原始输出包括逐批的记录数、命中请求与候选引用数、FP32 距离和有序键摘要，独立的完整有序键数组，以及 SQ 和绑定 SHA-256。原始输入的扫描按项目 CPU 锁记录，只有完整收据通过后才能开始性能比较。

## 实轨迹结果

正式核验覆盖两遍各 1,024 条查询。五条路径各重算 80,870,579 个 FP32 距离，逐个匹配相同候选在关闭复用路径中的位模式，32 批的距离摘要也均匹配 E032。全部 2,048 次查询的有序 top-10 距离及 ID 匹配冻结结果。每遍命中来源数据集 10,240 个真实近邻中的 9,735 个。[正式收据](results/scores-002/run.json) [逐批摘要](results/scores-002/raw/scores.csv) [有序 top-10 键](results/scores-002/raw/keys.npz)

| 复用策略 | 收集轮 | 使用此前返回的页请求 | 从此前返回取数的候选引用 |
|---|---|---:|---:|
| 关闭 | 公共基线 | 0 | 0 |
| 发令时检查 | 首轮 | 0 | 0 |
| 发令时检查 | 确认轮 | 0 | 0 |
| 段发布时检查 | 首轮 | 582,076 | 1,394,539 |
| 段发布时检查 | 确认轮 | 581,586 | 1,393,532 |

每条路径使用 31,143,678 条逻辑页命令。对四个绑定计划所用的物理来源取并集，共保留 506,431 个不同生产者返回。生产者从原始向量文件填充了 40,720 个请求区间中的空缺行，再为命中消费者供应归档的字节。[绑定与载荷摘要](results/scores-002/raw/scores.json)

## 复现

在仓库根目录使用新 run ID。下例复用已封存的实际命中绑定；若先重生成计划，则替换 `B`。两组历史 CUDA 前端分别采用发令时检查及提前在段发布时检查，共四套命中绑定。关闭复用作为第五条路径。每条路径都重算全部候选，逐个与该批关闭复用路径的 FP32 位模式比对，并匹配 E032 的独立实测摘要。

```bash
E=experiments/E034_bounded-page-reuse
P=.venv/bin/python
B="$E/results/bindings-002/raw"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B "$E/code/record.py" repro-score-fixture cpu "$P" -B "$E/code/score_fixture.py"
"$P" -B "$E/code/record.py" repro-scores cpu "$P" -u -B "$E/code/scores.py" '{raw}' \
  --plan "issue_first=$B/issue_first-hits.i64" --plan "issue_confirm=$B/issue_confirm-hits.i64" \
  --plan "publish_first=$B/publish_first-hits.i64" --plan "publish_confirm=$B/publish_confirm-hits.i64"
```

原先的 scores-001 因旧记录器跳过零字节输出，无法验证空绑定文件 SHA-256，读取完整向量前退出。bindings-002 的新收据也为合法空文件写入哈希。正式 scores-002 的 CPU 参考使用 `posix_fadvise` 对当前批与下一批涉及的只读文件区间做预取。额外评分和 CPU 内存拷贝只用于实际载荷正确性，模型时间独立由回放生成。
