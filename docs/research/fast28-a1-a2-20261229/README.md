# T233 · Background 和 Motivation 两处补充

2026-12-29 已把作者确认的 [T232 中英文逐句提案](../fast28-revision-plan-20261229/changes.md) 写入[正式稿](../../../paper/main.pdf)。[修改前后对照](applied.patch) · [构建文件摘要](merged.sha256)

- 第 1 页 [§2.2](../../../paper/sections/background.tex#L30) 区分页缓冲未命中时的感测与主机请求的回传范围。单次读取不能跨页，长度为 64 B 至 4 KiB，起始地址和长度均按 64 B 对齐。依据为 [OCP HBF v0.7.0 §4.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=15)。
- 第 2 页 [§3.1](../../../paper/sections/motivation.tex#L59) 按 [E057](../../../experiments/E057_tuned-recall/README.md#L21) 说明模拟的 16 条 HBF 通道各为 192 GB/s，GPU 总接收上限为 3 TB/s。该设置仅对应图 1 和表 2 的实验。

独立审阅人确认两份源文件与原稿仅相差获准的 A1、A2，包含对应中文注释。各段各增一排印行。作者的 README 补充、图表、工作页和实验记录未改动。未启动实验。

在项目根目录执行 `make -C paper verify` 和 `git -C paper diff --check -- sections` 均通过。四页 Letter 正式稿逐页渲染与审阅版一致，第 3、4 页与原稿渲染一致，参考文献从第 4 页开始。无未解析引用或越界，保留模板原有的宏包提示和三处参考文献行宽不足提示。

后续从当前正式稿继续。按[后续计划](../fast28-revision-plan-20261229/README.md#L23)，下一步说明索引占用与读取并发的选择依据，联合选择收益仍待验证。G3 HOLD。
