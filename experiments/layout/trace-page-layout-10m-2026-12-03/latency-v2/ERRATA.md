# 字段修正与中间工件

1. V1 REPORT.md 曾把 merge_service_ps 列写作 HBF Lat/批次。现在标签为 GPU候选合并服务/批次；数值未改。merge_service_ps 不是 HBF 时间。
2. V2 初次导出的 quality.json 为 A-cache 复用 A 的完整质量汇总，其中 scored/page_mate_scored 也被复制。这两个物理评分计数不能复用，已改为 null 并说明未统计完整 4096 查询的 A-cache 评分数。recall/pages/rounds 等导航质量计数仍可复用；实际 8 查询评分数来自独立 V2 路径，未受影响。
3. preliminary.tgz 保留修正前的中间快照，不是最终报告的数据源。最终以 analysis/results.json、data/quality.json 和 final_evidence.tgz 为准。
4. gpu/INITIAL_NVRTC_FAILURE.json 是首次 NVRTC 工具链组合失败，不是后续 nvcc cubin 校准失败。后续成功证据为 gpu/validation.json 和 gpu/control_pipeline.json。
5. initial_two_worker_incomplete 为只停止本实验进程后保留的未完成模拟，不参与调参、插值和最终比较。调整执行并行度后重新运行全部计时用例。模拟内部资源没有改变。
