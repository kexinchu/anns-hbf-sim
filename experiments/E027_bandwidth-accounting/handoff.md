# E027 · 带宽分解与历史对照交接

2026-12-17 UTC。工作树基线 c58dd196480cca6343c08d92487a59fa3953a584，原有未提交文件保留。复现需同时保留[归档清单和哈希](results/replay-001/run.json)、[配置与脚本快照](configs/versions/replay-001)、E020 控制器、E021 测试服务、E022 的三组计时与 E025 的原始页和掩码。仅靠提交号无法恢复全部数据。

## 任务与验证

- T078 history27 只读梳理早期方案。T079 limits27 只读复算服务时间和达到目标的必要条件。协调者复查并合并至[历史方法表](analysis/methods.md)及[目标核算](analysis/limits.csv)。
- T081 协调者维护项目和 E027，加入驻留计数器、生成独立供页和端到端诊断。Python 3.12.3、NumPy 2.4.3、g++ 13.3，使用 /tmp/anns-e027-replay.lock，一个 CPU 线程。唯一新增运行 replay-001 退出 0，汇总与绘图退出 0。没有失败运行和阻塞，未使用 GPU 和网络。
- T080 audit27 使用 /tmp/anns-e027-review.lock，最多两个 CPU 线程。[复核说明与命令](handoff-review.md)及[独立结论](verification/review.md)覆盖 11 个配置、两遍及合计、原始时间线和汇总表。未再次测量 GPU。

## 复现

从仓库根目录执行。前两条是已完成的归档命令。新运行应同时替换两处 replay-001 为新 ID，原始目录不可覆盖。分析脚本读取本轮固定的 replay-001 数据。

```bash
E=experiments/E027_bandwidth-accounting
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E027 replay-001
.venv/bin/python -B "$E/code/replay.py" replay-001
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$E/analysis/report.py"
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$E/analysis/figure.py"
```

## 结论与下一步

[主报告](README.md)记录 H039 与 H040 在固定页序、每页有效字节和旧 GPU 服务计费下成立。存储连续供页为 1.365 TB/s，去掉等页和 HBM 争用后 GPU 服务上限为 1.378 TB/s。理想无冲突和计算加速只用于归因。保留 G3 和仅并行分段基线。下一轮应同时测发页前的低成本 bank 选择和 GPU 非评分服务的合并或并行，按相同查询、召回、显存和延迟检查净收益，并报告缓存与 HBM 假设的敏感性。

## T082–084 补充复盘

2026-12-17 UTC，工作树基线不变。T082 review_ivf_history 只读核查 1M 候选计时、旧介质与预取。T083 review_effects 只读检查 E017–022 的实验配对、增益和反例。T084 协调者复用 E021 确认轮和 E022 对照建立连续序列，整理[读者版复盘](analysis/retrospective.md)、[五配置](analysis/sequence.csv)、[11 个配对](analysis/effects.csv)和[图](figures/effects.pdf)，并更新项目及本实验元数据。F284 是新增派生量，归档 T080 复核仅涵盖 F276–283。E007 同等召回提升从取整 QPS 计算的 4.44% 校正为源表未舍入的 4.43%。之前的原始结果、设备及 G3 结论不变。

在项目根目录执行 `env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B experiments/E027_bandwidth-accounting/analysis/effects.py`，退出 0。只读历史表生成汇总，无性能运行、GPU、网络或新增阻塞。数据与结论沿用原实验局限。后续如更新设备标定，应重新配对同一次确认轮，核查新旧控制的服务周期及相同有序结果。

补充检查中，一次临时交叉检查对批大小使用整数匹配 CSV 文本导致未找到行，统一为字符串后 22 个引用行、周期与占比均核验通过。PDF 首版有字体类型警告，改用与原图一致的嵌入方式，已重新渲染并目视确认。文档链接、任务单及单实验、全项目严格校验通过。

## T085–088 代码与研究边界复核

2026-12-17 UTC，基线 c58dd196480cca6343c08d92487a59fa3953a584，未覆盖历史数据。T085 check_submission 只读复核代码、校准和本机与模型分界。T086 check_novelty 对照规范和直接先例。T087 check_bank_model 审查等效单元、排队反例与并发条件。T088 协调者逐项核对原论文、代码和归档表格，记录[机制、先例与待验证设计](analysis/research_questions.md)及 F285–286，更新本实验和项目目录。原 T080 复核对象维持 F276–283，新增设计没有实验结论。

从仓库根运行 `python3 -B experiments/E027_bandwidth-accounting/analysis/submission_audit.py`，返回 0。复核实测、标定投影、单页回传预算及 E026 的离线阈值对照。公开资料检索首次解析把工具返回的文字当结构读取，改为处理原始文本后已核查原文。无性能运行、GPU 使用或未解决的工作阻塞。后续先验证实际协议下缓存、发令粒度与反馈可用时间，再决定是否做实现。未改变项目方向。
