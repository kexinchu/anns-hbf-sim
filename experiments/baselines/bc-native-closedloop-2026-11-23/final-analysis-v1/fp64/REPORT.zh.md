# 最终输出正确性审计

全部通过。实际执行了 218 个 selected/辅助对照 case（170 次 timing、14 次 counter、34 次 profile）的原始向量 FP64 核验：1,895,040 个返回距离与原始 SIFT FP32 分量重算的 FP64 平方 L2 **逐值完全一致**，最大误差为 0。每个 query 的十个 ID 均唯一、范围有效，距离有限且有序；严格 recall 与各 adapter 报告一致。没有使用宽松误差阈值。

另外独立检查了 10 个旧版 anchor，当前最终查询集也全部通过；anchor 仍仅作时间漂移参照。合计 228 个 case、1,997,440 个距离。基准数据、query/truth、binary SHA、配置绑定和五轮 test/counter/profile 完整覆盖均通过。

四个预声明页面缓存开关对照，共 24 组配对（五轮 test 加一轮 profile），返回 ID 和距离全部相同。70 组 timing/counter 比较中，37 组完全相同、33 组不同；33 组均属于 PipeANN 异步路径，双方已各自通过独立 FP64、唯一性和 recall 审计，不能偷换为同一结果路径。AiSAQ 的 30 组均相同。

详见 `summary.json`、`cases.csv`、`timing_counter_comparisons.csv`、`cache_on_off_pairs.csv` 及每个 case 的逐 query CSV。本审计只验证已保存输出，不执行新搜索，不提供设备服务时间或性能排名。
