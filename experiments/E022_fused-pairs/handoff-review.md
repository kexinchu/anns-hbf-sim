# E022 · T061 独立复核交接

验证者 verify_pairs。基线 c58dd196480cca6343c08d92487a59fa3953a584。工作范围限于本文件和 [verification](verification/)。CPU 单线程、独立文件锁、无网络，未访问 GPU 或改写归档。以 [H030 预登记](README.md) 的目标、E018 分段口径和 E021 协议、时间边界、预算为准。

## 复算命令

从仓库根目录执行。Python 3.12.3、NumPy 2.4.3、g++ 13.3.0。输出为验证器独立推导的 CSV，重放时用 cmp 核对已存推导，不修改原始结果。逐页复核的 C++ 共享库在 verification 下的临时子目录中编译并回收，未执行运行目录中的动态库。

```bash
set -e -o pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
V=experiments/E022_fused-pairs/verification
review_pairs() { flock /tmp/anns-hbf-e022-verify.lock nice -n 15 .venv/bin/python -B "$V/$1.py" "${@:2}"; }
review_pairs reference | cmp - "$V/reference.csv"
review_pairs tiles | cmp - "$V/tiles.csv"
review_pairs gpu smoke-002 head-smoke gpu-001 gpu-002
review_pairs paired gpu-001 gpu-002 gpu-002:repeat | cmp - "$V/paired.csv"
review_pairs split split-001 parallel-001
review_pairs prices main-001 confirm-001 repeat-001
review_pairs events main-001 bills.csv fused
review_pairs events confirm-001 bills.csv fused head
review_pairs events repeat-001 bills.csv head
review_pairs events parallel-001 bills.csv parallel_cold
review_pairs provenance
review_pairs summary
```

## 复核方法和边界

- reference.py 使用 E019 已排序的倒排记录在批内的相对物理行，结合 E016 物理页序和查询所属列表求出所有完整的查询与位置键、所有者位图和每段的回传字节。另核对原始 posting_ids 与全部常驻头互斥。T059 使用原始倒排 ID 和重新生成的全库物理布局，来源与实现不同。
- tiles.py 按查询和头编号从小到大标记行，核对原分段和静态所有权的 64 行评分块数。gpu.py 验证每种方案的有序答案、命中、SHA-256、原图与合并发页描述符、预热后的随机交错和本机内存峰值。原子竞争的获胜列表不唯一，只检查其实际键集合和完整工作量。
- prices.py 通过原始 E021 非插桩测量和 Nsight 标定、E018 归档费率及当轮事件重建每项账单。split.py 从 E019 每列表的槽位、当前活跃头和原始偏移恢复两段的元数据及前缀。events.py 据分段账单重建调度、缓冲、各遍时间和字节，抽样逐页重放。独立使用 E021 验证者的调度检查及 E020 验证者的小根堆时钟。provenance.py 复核清单和源程序快照。
- 仅 GPU 实机采集由协调者完成，本复核不重跑 GPU、原始索引训练及全量距离真值计算。85 GB 数据镜像依清单做尺寸和修改时间核对。测试中的 H200、HBM 与 HBF 都是模型。详见[复核结论](verification/review.md)。

## 状态与下一步

T061 已完成。上列各项验证最终退出码均为 0。三份推导 CSV 首次由上述生成器输出重定向写入，核对命令列出等价的只读 cmp 方式。prices.py 初次手抄静态索引预算校验值有 1,120 B 偏差，已以真实偏移表长度、末偏移核查并修正验证器至 405,299,680 B，原模拟数值正确。未修改实验与归档。

复核通过不意味着 H030 获得支持。按预登记条件，原子按行合并吞吐下降。静态最小头路径在加强对照上的优势依赖忙期 HBM 计费。下一项最有信息量的独立实测是同工作量下比较原子、最小活跃头和并行分段的真实 HBM 读事务与 GPU 完成周期。
