# 设计细节计划的证据索引与局部双语建议

基线为主树 T236 的 `paper/main.tex`、四个 `paper/sections/*.tex` 与 `paper/main.pdf`。按 `docs/research/fast28-design-merged-20261229/merged.sha256` 校验 12 项全部匹配，设计源码摘要前 12 位为 `4b8868c934e8`。已查看第 4 页的双槽占位。本文只交付计划和局部桥句，未编辑论文、编译或运行实验。参考的是现稿、已归档说明与预登记，未打开程序、日志、结果文件或据此复算历史数据。

## 证据怎样使用

主树为 `/home/kexin/anns-hbf-sim`，另一个工作树 2b70 为 `/home/kexin/.codex/worktrees/2b70/anns-hbf-sim`。路径均从对应树根开始。实验项的其余路径相对表中目录。两树的同名编号不可互换。模拟时间和本地 GPU 功能核验分列。所有历史数字用于说明取舍，均不作为本次新结果。

| 依据 | 文档和位置 | 能支持的决定及限制 |
|---|---|---|
| P0　主树 | `PROJECT.md` 当前状态、目标和风险，`paper/README.md` 45–110 及作者补充，`paper/evidence.md` 5–9、30–53、75–79，`docs/research/fast28-two-challenges-20261229/{README,research,review,bridge}.md` | T234 两项挑战和九组归因沿用 T236 章节号。主图目标为满足召回和尾延迟、完成维护的最高稳定到达率。GPU 生成与回收曾从已有排名起步，在线入口至返回的全部工作尚未共驻联通。 |
| P1　主树 | `paper/sections/motivation.tex` 15–88、89–159、160 至末，`paper/sections/background.tex` §2.2–2.3，`paper/sections/design.tex` 4–21、57–65 | 表 2 是单批、不合并跨查询的读、2 µs 感测、无刷新。最高 41.23% 是任一通道回传时间的并集占比。表 3 是另一配置，最多两批、35 头、20 µs、百万次前台感测触发固定暂停。2 ms 档 GPU 每批平均等页由 0.104 增至 1.148 ms。两表都没有量出图 2 中 C 的推迟。10 ms 均值不能代替尾延迟上限。 |
| P2　2b70 | `experiments/E036_locality-service/` 的 README 7–21、`verification/preregistration.md`、`writing-plan.md` 26–35、43、69、79 | 30M 主记录、7,000,303 份副本、499,697 个填充或预留位置，共 37.5M 行，按 1,024 B 为 38.4 GB。93/38 从 256 条校准查询选得。边界复制、不同查询的行归属和批内有效向量定义有来源。只借索引和计量口径，不引入归属转移或 20 µs 的性能。 |
| P3　主树 | `experiments/E039_gpu-ftl-sg3/` 的 README 21–36、50–55、67–86、109–140，`configs/{protocol,list-order,pipeline}.md`，`paper/evidence.md` 24–29、40–53 | 请求含通道内地址、落位和代次。通道读 ID 在末拍归还，全局请求额度在落位成功确认后归还，槽等评分。路由种子必须保留。普通列表按目录发，槽边界才截断。SG3 只读 FP32 计价，B64，在途批数与活动组数的上限依次为 1/1、1/2、2/2，物理双槽和分组不变，吞吐依次为 25,520、27,872、38,955 QPS。最后一步平均批响应 2.296 增至 3.196 ms。另有快速 GEMM 路由普通页序 39,462 QPS 强参照。 |
| P4　主树 | `experiments/E049_original-serial/` 的 README 25–52、83–99 及 `configs/protocol.md` | 一批在途仍可有批内重叠。真正串行要求前一组完成后再发布下一组。该实验保留适配器的批内共享，原 SPANN 适配器 35 头与主辅布局、表 2 各自不同。不能把两种索引之差解释为纯流水收益。 |
| P5　主树 | `experiments/E053_slot-flow/` 的 README 13–35、51–61，`configs/{protocol,admission}.md` | 2 GiB 双槽只改变首组分界和路由优先级。1.5 GiB 是 393,216 页，FP32 的 38,955、37,687、39,528 QPS 分开归因，原先优先就绪评分。路由优先是看过分界数据后补的消融。校准后的 GEMM、1.25 GiB 首组约 43,040 QPS 是另一组。 |
| P6　主树 | `experiments/E054_subslots/` 的 README 5–32、65–71，`configs/{protocol,gate}.md`，`experiments/E062_fine-prefetch/` 的 README 13–30、54–70 及 `configs/protocol.md` | 同一 4 GiB 池，按组序号循环落位。四槽限三组主价 43,204.58 QPS，双槽校准价 43,039.88 QPS，高价四槽 42,887 QPS。缩池仅做地址检查。64 MiB 分组时固定已测最高 39,195.65，动态 41,020.19，取消额外控制保底 42,073.29，均低于原四槽。全为 SG3 只读闭环。 |
| P7　2b70 | `experiments/E063_spann-forward/` 的 README 55–82，`configs/{protocol,order,payload}.md`，`analysis/accounting.md` 5–31，`provenance/README.md` 9–23 | R2，四个 1 GiB 槽限三组，128 MiB 暂存。按单个请求到队触发，临界值保留 256 次源读。写后重读只需等对应行写成。按计费说明第 17 行，刷新提交后新读走 NAND，不能用暂存尚未释放推断可继续直交。两遍分别排空，十万档重读和普通直交为 2,134、7,481 QPS。计入提示费用后，固定触发位置的预告排序未见净收益，最后到齐的页很少为直交页。GPU 重放只验证交付和有序键。不能把排空改善归结于末页预测。 |
| P8　2b70 | `experiments/E064_die-schedule/` 的 README 40–52、`handoff.md` 第 19 行、`configs/protocol.md`、`analysis/method.md` 5–27、`provenance/README.md` 20–26、51–53 | R2 连续四遍只在末尾排空，512 MiB 暂存。普通直交、按队列窗口、再加地址预告，十万档 9,479、11,421、11,294 QPS，百万档 12,074、17,519、17,478 QPS。预告没有额外增益。503 条的覆盖仅描述提交序列。十万档两种限时策略暂存峰值 294、286 MiB。两重让读、计时及停止条件见方法 17、25 行。 |
| P9　2b70 | `experiments/E065_die-layout/` 的 README 37–59、`configs/protocol.md`、`analysis/method.md` 5–35、`handoff.md` | 只看队列的限时让行，128 份停、96 份恢复，连续四遍。十万档均匀条带有 4 次停发。改成四组物理换址后普通编程有 56.47% 落入空窗，但无刷新有效带宽由 1.944 降至 0.934 TB/s，十万档排空吞吐由 11,080 降至 10,046 QPS。保留普通条带。每块至多触发一次。 |

查表时保留两个读模型的区别。主树 SG3 的双槽读因果对照在独立 plane、2 µs、无维护的条件下计时。2b70 E063–E065 采用 R2 6c121e7 的 16 通道、每通道 4 个裸片、每裸片 32 个 bank、感测 2 µs、编程 100 µs、擦除 1 ms。前台每 ns 至多发一页、全局请求额度 20,000、每通道最多 128 个前台读 ID，维护队列分开且共享介质和链路。命令间插读和这些时价均为研究模型。机内 GPU 的功能验证不构成 H200 与 HBF 的实测。三组都不足以证明多代或长期无积压。

## 计划复核

**算术与顺序。** 推演的两槽、每槽两页、两个额度只为手算。X 的 6 次读和 Y 的 3 次读都按请求身份确认。示例一条合法顺序为发 p0、p1，收 p0，发 p2，收 p2，发 p3，收 p1，更新 A，发 p4。此时 p3、p4 仍在途，需再收其一才能发 p5。若图不展开 p3，A 缺 p1 且 B 还在收 p2 也是此前的合法瞬间。一页失配不能降低缺页计数。X 的有效字节只计 ID 1–16。P6 的满槽容量为 2³⁰÷2¹²＝262,144 页，减去 P7 计费说明第 22 行所用全局额度 20,000 页，尚欠 242,144 页。这是针对假想错误回收策略的反例。暂存预算按 7×2³⁰−6,790,201,440−160×2²⁰＝558,219,168 B 复算。双槽改四槽的相对差额按 164.70÷43,039.88 约为 0.38%。没有建议将公式写入正文。

**事实与引用。** 维持现稿对列表检索和同裸片命令约束的归属。未新增外部文献论断，未独立核验器件条款或研究首创性。细化的选择属于项目设计与上述条件模拟。建议的迟到写保护、跨代发布核查、新增消融以及稳定服务测试均属待验。任何代码状态、崩溃恢复或真实控制器能力都不由此推断。

**文字和图。** 保留原 §4.1–4.3 及已有段落。将图 2 占位内部 L26–50 的路径表改成计划中的时间线，保留 L24–25、51–54 的环境、图题含义和标签。原图内部三个步骤、三种来源和 A 释放后 C 可用的条件均应保留。只建议改图，尚无重排页数或成图字体检查结果。

## 可供作者选用的局部桥句

下面均为 `paper/sections/design.tex` 的 L3 局部插句。每处原文为空，前列现有相邻原句定位。没有替换或删除原句。各补一个独立关系，无法只改词来交代。最多新增六句。其余设计细节为中文计划，不建议把六页演算、所有参数及完整核验表照搬进正文。

**B1 · §4.2 L140 后。** 原句 “We can therefore limit prefetching independently of slot capacity, for example by allowing only three active groups in a pool of four slots.” 双槽若不与另一配置对照，读者容易把 A 的延迟普遍传给 C。沿用该段已定义的上限和目标槽，改善技术可靠性和一致性。依据 P1、P6。

In this four-slot configuration, if only A and B occupy slots, the GPU can reserve C’s designated slot while A waits.  
在这个四槽配置中，若只有 A 和 B 占用槽，GPU 就可以在 A 等待时为 C 预留其指定的槽。

**B2 · §4.2 L103 后。** 原句 “The bitmap identifies the queries for which the GPU must compute distances on that page.” 补充跨组归属，避免将一次取页解释为一次评分。改善清晰度和准确性。依据 P2、P3、P6。

If a list spans two groups, the GPU uses the same query bitmap for both parts of the list.  
如果一个列表跨越两组，GPU 对这个列表的两部分使用同一份查询位图。

**B3 · §4.2 L133 后。** 原句 “The GPU can then issue reads for the next batch while scoring the current one.” 把调度优先级和提前回收联系起来，说明普通重叠还留下什么等待。改善新意呈现和清晰度。依据 P3、P5。

If the GPU always scores ready groups first, it may free a slot before it has selected the next batch’s lists.  
如果 GPU 总是优先为已就绪的组评分，它可能在选出下一批的列表之前就已释放一个槽。

**B4 · §4.3 L165 后。** 原句 “If another foreground read would consume the reserve, the controller starts a refresh and stops admitting reads of the old block contents.” 原句未交代触发者去处，补充旧读与等待者的分界。改善技术可靠性、清晰度。依据 P7、P8。

The controller queues the triggering request for delivery from the refresh buffer.  
控制器将触发刷新的请求排队，等待从刷新暂存区交付所需页。

**B5 · §4.3 L193 后。** 原句 “Our model caps these extra windows at a total of 6.4~ms per block.” 让读结束条件要覆盖队列始终有读的情形。改善技术可靠性和清晰度。依据 P8、P9。

When the window expires, the controller closes the die to new foreground reads even if more requests are waiting.  
窗口到期时，即使还有请求在等待，控制器也会停止向该裸片发出新的前台读。

**B6 · §4.3 L207 后。** 原句 “It resumes submissions when buffer occupancy reaches a lower threshold.” 明确空槽仍受全局背压限制，避免把释放解释为立即发令。改善清晰度和一致性。依据 P1、P9。

During this pause, even a group with a free slot and available request credits must wait to issue its first read.  
在暂停期间，即使有空槽和可用的请求额度，一组候选也必须等待才能发出首个读请求。

## V1 独审意见的处置

| 涉及位置 | V2 的处理 |
|---|---|
| O2 · 概览和图 2 | 限定查询侧两种回收，另标暂存释放。双槽中 C 等待槽 0，四槽限三组中 C 对应槽 2。补充减少重读可能改变其他组和排空的间接作用。B1 移至 §4.2 的四槽配置后。 |
| §4.2 · 推演 | 保留六页手算，说明裁剪、代次和额度均为示意。新增满组超过额度的错误规则反证，与过早覆盖、免除维护两种错误分别核查。P3 分清上限与分组。 |
| R3 · §4.3 | 以 P7 计费说明第 17 行为准，给新直交请求明确提交边界。另列提交判据为待核实项。B4 明确触发请求排队。B5 只限前台读。P7 标明排序增量计费。 |
| R4 · 暂存 | 核实 2b70 E064 交接第 19 行有峰值依据，原证据质疑已撤回。P8 保留出处。计划举 P9 的 README 第 55 行的四次停发，与使用的暂存配置对应。 |
| 评估归因 | 三行的活动上限改写为 1、3、3，分别看相邻两次变化与刷新的交互。分界与优先级另设双槽四组对照。双槽和四槽之间只报整套配置差异。所有联合比较均待验。 |
| 落笔范围 | 章末按小节给出正文落点、关键数字和后置材料。保留 T236 基线、原文和技术结论。 |
| R5 · V2 的窗口示例 | V3 只将两处 10 µs 修为 16 µs。累计上限 6.4 ms 等于 400 个 16 µs，按整窗扣减后剩 16 µs 可达，例如先用 199 个 32 µs 窗口和一个 16 µs 窗口。每次判断 50 ns 另计。 |

审阅结论见 [review.md](review.md)。设计计划获准、授权改稿、实验结论成立需分别判断。
