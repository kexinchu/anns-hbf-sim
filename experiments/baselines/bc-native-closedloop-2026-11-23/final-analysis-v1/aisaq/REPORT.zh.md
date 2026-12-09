# AiSAQ 最终证据审计

全部通过。六个冻结配置对应的 30 次 timing、6 次 counter、6 次 profile 均完成独立字节证书核验；12 次带计数运行逐 query 满足 PQ 请求数/字节数为零，graph bytes = native n_ios × 4096。六条 profile 的全部 192 个 query，stage 事件与请求数、字节数、非空批次数逐项一致。成功完成校验来自冻结 v3 completion guard，因此这些字节是已完成的 host 请求字节。

同配置五轮 timing 与 counter 返回结果全部一致；profile 按原始 query ID 对齐 test 子集后也全部一致。每个配置七次运行的缓存列表 hash 完全一致。连同 revalidation 的缓存审计共检查 156 次导出、50 个严格参数组；38 组具有重复观测，有序列表与节点集合均无差异。训练输入和策略被冻结，列表仍是每进程重新生成，并非预载冻结列表。

| 模式 | 线程 | L | 缓存节点 | test recall@10 | test 字节/query | profile 非空 graph 批次/query | profile graph 调用占比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| full-aisaq | 1 | 35 | 50,000 | 96.5234% | 196,052 | 7.5000 | 72.25% |
| full-aisaq | 8 | 35 | 50,000 | 96.5234% | 196,052 | 7.5000 | 83.25% |
| full-aisaq | 1 | 70 | 50,000 | 99.3945% | 312,576 | 11.5000 | 69.58% |
| full-aisaq | 8 | 70 | 50,000 | 99.3945% | 312,576 | 11.5000 | 79.76% |
| full-resident | 8 | 35 | 125,000 | 96.8848% | 142,620 | 6.1875 | 70.83% |
| full-resident | 8 | 70 | 125,000 | 99.4043% | 260,368 | 10.5625 | 75.63% |

**边界：这里证实的是完整 host graph 读调用占据多数已观测 query 时间，不能据此声称 NAND sense、bank 不均衡或 HBF 带宽是瓶颈。** 调用区间包括 host 提交、内核处理、排队、等待及 completion 返回。profile32 的比例不是未插桩 test1024 的时间分解；非空 graph 批次不是通用依赖 DAG 深度。全部 selected full 路径没有外部 PQ I/O，因而本轮不能拿外部 PQ 等待来解释这些最强配置的残余。

`summary.json`、`selected_summary.csv`、`cases.csv`、`output_identity.csv` 提供汇总；`bytes/` 保留 42 个逐 query 字节证书，`stages/` 保留 6 组逐 query 阶段区间与对账结果。所有操作均为离线分析，没有新搜索或设备测量。
