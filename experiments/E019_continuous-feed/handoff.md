# E019 实验交接

协调者 T050。基线 c58dd196480cca6343c08d92487a59fa3953a584，所有本轮新增内容均在 experiments/E019_continuous-feed、tasks/T047.yaml 至 tasks/T050.yaml 和 PROJECT.md。未提交其他工作区变更。命令和费用边界见 [README](README.md)，各 run.json 有输入与输出哈希。未下载额外数据。原始目录只读保留，新跑请换 ID。

- [T047](handoff-media.md) 负责控制器，三阶段有序事件队列，逐时钟与 E016 核验。
- [T048](handoff-work.md) 负责 76 批和每个物理页的逻辑归属。原始引用在 refs-001。
- [T049](verification/review.md) 负责独立计费、时钟、记录守恒、基线和排名。
- T050 负责 gpu-001、order-001、ordered-001、matched-001、arrival-001、roof-001、audit-001、sensitivity-001、refine-001、factor-001 与 verify-001 的采集和汇总。gpu-001 结果完整，退出前后日志存在五次无堆栈的异常钩子提示，详见 README。

首选 [同池配对](analysis/same_pool.csv) 和 [双因素消融](analysis/factor.csv) 做归因。主检验只使用 [主网格](analysis/primary.csv)，[加密点](analysis/refined.csv) 和低成本反事实不代替它。E018 计费投影和 E019 分派成本来源不同。B48 和 B64 计时也分两轮，不能把跨轮差异完全归给批量。

优先研究按原段组织数据、让 CQ 只修正跨界页。消除 GPU 主机同步的价值要和已计入的分派费用分开计量。保留连续整组预留这个更强的对照。H200 与 HBF 的端到端结果依赖条件模型，不能据此作器件实测或普遍优势推论。
