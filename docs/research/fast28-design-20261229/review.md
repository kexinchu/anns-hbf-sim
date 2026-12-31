# T235 · 独立审阅与交接

2026-12-29 UTC · [稿件入口](README.md) · [中英对照](bilingual.pdf) · [源码对照](changes.md) · [任务](../../../tasks/T235.yaml)

作者要求先完成设计稿，可用图占位。Writer 起草，Reviewer 先独立读前文与中英文候选，再查改动依据和渲染版。初审要求修订，第二轮及整稿排版复审通过。以下分数针对写作和技术表述。独审根据已有材料核对了与相关工作的区别，尚未验证首创性。

| 单元与版本 | 新意呈现 | 技术可靠性 | 清晰度 | 准确性 | 一致性 | 可读性 |
|---|---:|---:|---:|---:|---:|---:|
| §3.3 现稿 | 6 | 8 | 7 | 9 | 6 | 8 |
| §3.3 可选过渡终稿 | 8 | 9 | 9 | 9 | 9 | 9 |
| §4 含图 2 初稿 | 8 | 7 | 8 | 7 | 7 | 9 |
| §4 含图 2 终稿 | 8 | 9 | 9 | 9 | 9 | 9 |
| §5.1 初稿 | 7 | 8 | 7 | 8 | 8 | 8 |
| §5.1 终稿 | 8 | 9 | 9 | 9 | 9 | 8 |
| §5.2 初稿 | 8 | 7 | 7 | 8 | 8 | 8 |
| §5.2 终稿 | 8 | 9 | 9 | 9 | 9 | 8 |

原稿无 §4 和 §5，两节原文不评分。新稿每项均达到 8 分，六条意见均已解决。设计稿可单独采用。原 §3.3 强调联合调优的设问仍有引出另一条主线的风险，建议合用已审的两句过渡。

## 审阅意见与修改依据

| 位置 | 审阅发现与改动 | 依据 |
|---|---|---|
| [§3.3](transition.patch) | 索引占用和并发之间的取舍保留。将第 177、180 行改成并列提问，让下一节逐一回答。 | [既定计划](../fast28-two-challenges-20261229/README.md)与[当前目标](../../../paper/sections/motivation.tex#L162) |
| [§4 第 1–2 段](sections/overview.tex#L4) | D1。只说明最后一页到达会漏掉前一组的结果更新。现稿明确两项必要条件，并把选列表阶段产生的初始候选保留在最终结果中。 | [作者给出的查询路径](../../../paper/README.md#系统怎样回答一次查询)与[路由种子](../../../experiments/E039_gpu-ftl-sg3/README.md#L53) |
| [§5.1 页面布局](sections/design.tex#L7) | D2。把并行发页限定到列表选定后，说明少取辅助列表的召回代价。93 与 38 取自同一份聚类头排名。和 §3.2 的 35 头配置分别陈述。 | [SPANN，第 3–5 页](https://proceedings.neurips.cc/paper_files/paper/2021/file/299dc35e747eb77177d9cea10a802da2-Paper.pdf#page=3) 支持头选择和边界复制。[主辅列表](../../../experiments/E049_original-serial/README.md#L83)与[条带布局](../../../../.codex/worktrees/2b70/anns-hbf-sim/experiments/E065_die-layout/configs/protocol.md)属于本项目 |
| [§5.2 仲裁](sections/design.tex#L118) | D3。区分每块预留的 256 次源读、维护步骤之间最多放行的 256 次前台读。额外窗口用于继续处理已排队的读。6.4 ms 仅为每块额外让行的累计上限，排空与擦写另计。 | [E063 刷新规则](../../../../.codex/worktrees/2b70/anns-hbf-sim/experiments/E063_spann-forward/configs/protocol.md)与[E064 页间仲裁](../../../../.codex/worktrees/2b70/anns-hbf-sim/experiments/E064_die-schedule/configs/protocol.md#页间仲裁) |
| [§5.1 批内共享、槽位及下一批](sections/design.tex#L32) | D4。用位图保留查询归属。槽位复用时更新代次，确认页已落位再归还额度。组评分后释放槽，提前选择下一批列表。说明小组开销和 HBM 争用。 | [E039 命令与确认](../../../experiments/E039_gpu-ftl-sg3/README.md#L31)、[E053 准入](../../../experiments/E053_slot-flow/configs/admission.md)和[E054 组数上限](../../../experiments/E054_subslots/configs/protocol.md) |
| [§4 例子](sections/overview.tex#L57)与[§5.2](sections/design.tex#L78) | D5。区分缺页和最后发出的请求。控制器使用到队需求，同块直接交付，同裸片异块可让行。区分读写发令限制和本文选择的原址重写模型。 | [OCP HBF v0.7.0 §11.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118)、[E063 旧引用与交付](../../../../.codex/worktrees/2b70/anns-hbf-sim/experiments/E063_spann-forward/verification/README.md) |
| [图 2](sections/overview.tex#L24)与[§5.2 结尾](sections/design.tex#L137) | D6。将占位和示例放在一起，结束处回到 A 如何让 C 获得接收槽。保留暂存占满时的背压规则，具体阈值待实现节交代。 | [E065 暂存及背压](../../../../.codex/worktrees/2b70/anns-hbf-sim/experiments/E065_die-layout/configs/protocol.md#L11)及[主检出与另一个工作树的区别](../../../paper/evidence.md#两个工作树怎样引用) |

## 技术边界和核验

- 保留研究问题、约束、观测和已有数值。§1–3.2、图 1、表 1–3、参考文献库均未改。没有新增公式。页面示例按 4 KiB 除以 1 KiB 得四条向量，块按 1 MiB 除以 4 KiB 得 256 页。三个不同时间点是单页确认、全组具备评分条件和槽位释放。
- 新增设计描述面向不可变向量。模拟假设供电连续、数据可纠错、同一裸片可在相邻维护步骤之间服务读取。按整块原址重写建模。本文没有声称实物 HBF 已支持该机制、系统可从掉电中恢复或短流已证明稳态服务能力。参见[实现边界](../../../paper/evidence.md#原型已经接通到哪一步)。
- [完整预览](preview.pdf)共 6 页，原稿 4 页。§4 从第 3 页开始，图 2 与双槽示例在第 4 页。§5.1 从第 4 页左栏开始，§5.2 从右栏延续至第 5 页，参考文献从第 4 页移至第 6 页。未新增结论或附录。过渡替换使第 3 页少一行，单独采用两节的版本也为 6 页。
- 两节分别新增 67 和 146 行 LaTeX，含 24 和 66 对英中正文、标题、图注与图内标记。§3.3 另替换两对。主入口净增两行，构建依赖增一行。逐句校读稿使用源码行号对齐，正文 PDF 只有英文。
- 两个补丁均通过 git apply --check --whitespace=error-all。以基线副本先应用设计补丁，再应用衔接补丁，两版均通过 make verify。源码包 14 个文件和应用两份补丁后的构建输入逐字节一致。独立重编的 PDF 与审阅稿仅文件内部 ID 不同，正文文本一致。工作表分支编译通过，共 2 页。
- 复核第 3–5 页渲染，图内字高约 8 pt，图文编号一致。未定义引用、未定义文献、越界框均为零。原参考文献仍有 3 个字间距较松的排版提示，模板保留 breakurl 和 microtype 的既有提示。未运行性能负载，未更改原始记录。G3 HOLD。
