# T143 独立审核

T143 只读历史归档、新的 CUDA 产物与 EventLab 账本。审查者不运行性能实验，不预占 GPU。新的输出全部保存在本目录。总报告见 [review.md](review.md)。

## 验收条件

- P0-A 固定 LAION 30M 原始排名，按 93/38 生成查询位图与列表范围，再按 100 页切分。每遍 16 个 B64、242,413 条范围、11,559,448 页和 49,491,635 个评分对。每页和落位都要匹配，空列表、填充行和路由种子单列。原 GPU 的同桶并列顺序不确定，保留只用归档局部并列次序的冻结对照，另查不借助归档次序的独立发布。至少两个连续批次均不得回读计数、按结果决定下一核或逐组等主机许可。
- P0-B 实际 CUDA SQ 逐字核对并看它是否直接进入详细设备。队列有界，数据发布后才可见，末拍归还每通道 128 个读 ID，接收 ACK 归还 20,000 页信用，精排结束才归还两个 2 GiB 槽。检查小队列、回绕、延迟、重复、错误及跨槽，明确 CUDA 模拟完成和 EventLab 正式时序分别证明什么。
- P0-C 两遍必须分别完成 1,024 条查询。单遍最多 80,842,105,263 个 1/3 ps tick，命中至少 9,735/10,240，均值至多 10 ms，GPU 联合预算至多 7 GiB。分别检查旧账冻结、同 GPU 配对采样、传输和同步、接收与评分争用以及外推边界。独立 plane 与严格同 bank 均运行 2/3/4 µs。两遍重用同一批查询，经验 P99 仅代表这 16 批的最大响应。
- P0-D 在维护关闭时核对公开地址、块首、块内行、仲裁、缓存与 Core 路由，查每个样本事件与字节，查全量组及时钟。不能把内部 8 个 plane 作为 8 个主机可独立管理的 bank。动态刷新、媒体写入与故障迁移不在本次范围内。

## 复算

从项目根目录运行。仅依赖已有 NumPy、当前 E018/E021/E038 及原 2b70 树的归档数据。脚本不会载入历史代码，不接触 GPU。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
E=experiments/E039_gpu-ftl-sg3
.venv/bin/python -B "$E/verification/source.py"
```

[source.py](source.py) 按原名单与列表目录重新定位整页和查询归属，从每个范围与 100 页边界及两个槽的交集求可取范围，重建每页期望 SQ 字。可指定 `--commands 目录` 校验两遍原始输出，独立稳定次序另加 `--stable`。脚本重新计算归档前端与 CQ、批尾费用及原始命中。未重新计算浮点距离。

## 原始计费边界

E021 的固定项来自未插桩墙钟减去已识别 GPU 时间后的非负差，加 10 µs。E018 的 4 GiB 非流式分段继承 E017 的 CQ 与合并返回费用。[E017 原始标注](../../E017_accelerator-scaling/code/marked.py#L91) 中 CQ 含清零、模拟完成、消费和 ACK 回读。尾部含元数据上传、非距离核的归并和答案回读等。[外推](../../E017_accelerator-scaling/code/scale.py#L33) 保留未识别残差。旧账中这些部分不能全部解释为 CPU 或未经测量直接归零。

## 其他独立检查

在项目根目录执行。已归档的运行和验证目录保持只读。重新创建短样本时请用新的编号。行为核对仅需 CPU 和项目的现有构建。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
E=experiments/E039_gpu-ftl-sg3
V="$E/verification"
P=.venv/bin/python
"$P" -B "$V/source.py" --commands "$E/gpu/device-001"
"$P" -B "$V/source.py" --stable --commands "$E/gpu/stable-001"
"$P" -B "$V/producer.py"
"$P" -B "$V/production.py"
"$P" -B "$V/score_check.py" "$E/results/score-003"
"$P" -B "$V/score_check.py" "$E/results/score-004"
"$P" -B "$V/price_check.py" "$E/results/price-001"
"$P" -B "$V/price_check.py" "$E/results/price-stable-001"
"$P" -B "$V/live_check.py" "$E/results/live-003"
"$P" -B "$V/live_check.py" "$E/results/live-004"
"$P" -B "$V/live_check.py" "$E/results/live-005"
"$P" -B "$V/live_check.py" "$E/results/live-006"
"$P" -B "$V/distances.py" "$E"/results/live-{004,005,006}
"$P" -B "$V/micro.py" micro-repeat-001
"$P" -B "$V/publish.py" publish-repeat-001
"$P" -B "$V/ledger.py" "$E/results/matrix-001" "$E/results/price-001/raw/resident/fees.csv"
"$P" -B "$V/ledger.py" "$E/results/residual-001" "$E/results/price-001/raw/residual/fees.csv"
"$P" -B "$V/ledger.py" "$E/results/stable-001" "$E/results/price-stable-001/raw/resident/fees.csv"
"$P" -B "$V/ack.py" "$E"/gpu/ack-{live,matrix,residual}-001
"$P" -B "$V/ack.py" "$E"/gpu/ack-{stable-001,live-004}
"$P" -B "$V/ack.py" "$E/gpu/ack-live-005"
"$P" -B "$V/ack.py" "$E/gpu/ack-live-006"
"$P" -B "$V/archive_check.py" "$E/analysis/result-001"
"$P" -B "$V/closure_check.py" "$E/analysis/closure-001.zip"
```

[边界反例](bounds.cpp) 和[地址测试](address.cpp) 使用 GNU C++20，源码头文件快照与输出分别在 `bounds-001`、`bounds-002`、`address-001`。以下只写入新建的目录，初版编码预期退出 1，修正后预期退出 0。

```bash
mkdir "$V/check-repeat-001"
g++ -std=c++20 -I"$V/bounds-001" "$V/bounds.cpp" -o "$V/check-repeat-001/before"
"$V/check-repeat-001/before"
g++ -std=c++20 -I"$V/bounds-002" "$V/bounds.cpp" -o "$V/check-repeat-001/after"
"$V/check-repeat-001/after"
g++ -std=c++20 -I"$V/address-001" -Ibuild-e039/eventlab-overlay/include "$V/address.cpp" -o "$V/check-repeat-001/address"
"$V/check-repeat-001/address"
```

- [producer.py](producer.py) 核对 GPU 产物、局部秩、门铃和计时记录。[production.py](production.py) 核对无侧表实现与消融试验。逐字 SQ 检查另由 [source.py](source.py) 完成。
- [score_check.py](score_check.py) 按真实有序键重新计算命中，核对原始 CUDA 时间戳。从 score-003 开始另核对写入与评分的设备执行交集。[price_check.py](price_check.py) 对原始十进制数做有理数运算，在输出 tick 时才四舍五入。
- [micro.py](micro.py) 使用每种设定 157 条的小轨迹，核对每一拍标记、sector、读 ID、Core 路由、缓存、末拍和最终 ACK。[publish.py](publish.py) 测 257 页的尾门铃和七种错误费用格式。
- [ledger.py](ledger.py) 检查原始运行指纹、并发上限、所有 ACK 序号和门铃、两槽、批内计费、接收和评分重叠、各项时钟守恒。重建每组最早可见时刻时取批发布时间、上一组可见时刻及同槽上次释放中的最大值，加上该组发布成本。[live_check.py](live_check.py) 还比对实际消费的 SQ 与 E038 冻结账单。脚本不把接收序号当作绝对时间戳。
- [ack.py](ack.py) 将控制器完成序列反排，核对 GPU 独立检查给出的每组首末位置、输入命令及对应结果指纹。[archive_check.py](archive_check.py) 将发布包逐文件与本地原始记录比对，再用上述独立账本复查全部 16 行、8 个合并结果和每个分项。
- 真实载荷运行的 [live_check.py](live_check.py) 还依赖原始 38.4 GB 媒体文件和 30M 规范向量。抽查每组首、中、末页的有效行，测试原始媒体中的向量是否与对应 ID 的源向量一致。[distances.py](distances.py) 单独读取所有返回 ID 的规范向量，以 FP32 和 FP64 重建平方 L2 距离。请先生成对应的 `live-00N.json` 核验记录，已有记录可直接复用。
- [closure_check.py](closure_check.py) 逐文件检查紧凑载荷包中的原始记录，比较三次运行的命令路径与答案来源。用内存副本分别改动组账单、键、设备记录或移除媒体清单，检验这些情况是否被拒绝。原始压缩包保持只读。
