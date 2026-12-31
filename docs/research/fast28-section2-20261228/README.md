# 第二节 · 从并行取页到整组精排

[主稿 PDF](../../../paper/main.pdf) · [第二节源码](../../../paper/sections/background.tex) · [中英逐句校读](bilingual.pdf) · [原文与改稿](changes.md) · [补丁](applied.patch) · [更新前备份](before.tar.gz)

2026-12-28，T224。作者确认前一轮的分析方向，并已要求后续直接同步主稿。以当前 T214 对应的源码和 PDF 为起点，核对 50 份文件后写入通过独审的第三版。修改限定在第二节和两条参考文献。保留引言、作者的图 1、表 1 和表 2、模板及独立证据页。校读稿列出 63 组正文与图表说明，左侧为源码行号，正式稿只排英文。

## 证据与边界

| 正文 | 对照和结论 | 可追溯的原始依据 |
|---|---|---|
| [§2.1](../../../paper/sections/background.tex#L2) | 五种适配按各自设置比较，BANG 固定 160。单批、按查询发读、读与算不重叠、2 µs 感测。16 条通道中至少一条在回传的时间占比最高为 41.23%。有效带宽还要结合每条查询参与评分的数据量理解。 | [E057](../../../experiments/E057_tuned-recall/README.md) · [选点与口径](../fast28-obs1-20261228/metrics.csv) |
| [§2.2](../../../paper/sections/background.tex#L91) | 将 256 条查询整批落位需要 9.56 GiB，是合并同页请求的 35 头配置。另一组流水实验里，双缓冲均被占用时的 30 个批间供数空档占总时间 21.69%，这段时间 GPU 仍在评分。 | [E050](../../../experiments/E050_serial-sharing/README.md) · [E039](../../../experiments/E039_gpu-ftl-sg3/analysis/slot-gaps.md) |
| [§2.3](../../../paper/sections/background.tex#L116) | 精排组要等最后一页，全部 64 组各需 64 个模拟裸片。每 100 万次前台感测按块触发，最多两批、每批 64 条、20 µs 感测。仅在同一模拟内比较停顿时长。 | [E033](../../../experiments/E033_spann-refresh/README.md) · [分组](../../../experiments/E033_spann-refresh/analysis/coverage.csv) · [表 3](../../../experiments/E033_spann-refresh/analysis/closed.csv) · [配对分析](../fast28-refresh-20261228/README.md) |

表 3 列出关闭、1、2、4 ms，保留 52.6 ms 旧参数压力档在实验记录中。开刷新时汇总八种随机初值，每种重放 1,024 条查询两遍，关闭时使用确定性对照。2 ms 档的 237 个暂停累计 474 裸片毫秒，除以 64 × 716.609 裸片毫秒得 1.03%。该占比只含排空在途感测后的阻塞窗口。未触发的 95 个批次实例中有 45 个延迟增幅严格超过 1 ms。重复回放不能用来识别每次延迟的来源。

[OCP v0.7.0 §11.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118) 规定同一裸片上的命令发出限制。[§11.5.1.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=120) 允许主机在可纠错告警后安排刷新时机。连续阻塞时长由模拟指定。[FLINT §4.2](https://arxiv.org/pdf/2608.25062#page=7) 增设轮换平面以承接写入。[HBFresh §§4.1–4.4](https://arxiv.org/pdf/2611.36929#page=6) 选择迁写页、安排回收并跨裸片分散落位。第二节进一步提出在完成维护的条件下如何及时满足 GPU 精排组的读依赖。

## 独立审阅

独立写作者与审阅人逐轮核对双语源码和排版。各列按 10 分计，V3 已通过逐项和差异复核。评分仅评价本节论证与呈现。新意一列不代表已完成全领域查新。

| 小节 | 版本 | 新意呈现 | 技术可靠性 | 清晰度 | 准确性 | 一致性 | 可读性 |
|---|---|---:|---:|---:|---:|---:|---:|
| 2.1 | 原稿 | 9 | 9 | 9 | 9 | 9 | 9 |
| 2.1 | V1.1 | 9 | 9 | 8 | 7 | 9 | 8 |
| 2.1 | V2 | 9 | 9 | 9 | 9 | 9 | 8 |
| 2.1 | V3 | 9 | 9 | 9 | 9 | 9 | 9 |
| 2.2 | 原稿 | 8 | 8 | 8 | 9 | 8 | 9 |
| 2.2 | V1.1 | 8 | 9 | 8 | 9 | 9 | 9 |
| 2.2 | V2 | 8 | 9 | 9 | 9 | 9 | 9 |
| 2.2 | V3 | 8 | 9 | 9 | 9 | 9 | 9 |
| 2.3 | 原稿 | 6 | 8 | 7 | 8 | 8 | 8 |
| 2.3 | V1.1 | 9 | 8 | 7 | 7 | 8 | 8 |
| 2.3 | V2 | 9 | 9 | 9 | 7 | 9 | 8 |
| 2.3 | V3 | 9 | 9 | 9 | 9 | 9 | 9 |

1. V1.1 仍可能让读者误以为查询来自索引库、达到阈值必须立刻刷新、模拟已经计入迁移源读。第二版明确留出查询及模型边界，补充未触发批次的配对结果。
2. V2 将模拟事件写成物理写入次数，且两句话被跨页表格分开。第三版改为 237 个模拟暂停时段，表注交代开始计时的条件，并让页间衔接落在段落之间。
3. V3 独审通过。正式 PDF 和终审稿除文件标识外相同，逐页渲染和提取文字一致。主稿四页，文献另起一页。保留模板既有 breakurl、microtype 提示及文献三处行宽不足提示。无正文越界、缺字、未解析引用或 BibTeX 警告。隔离重建证据页后，文字及渲染与旧版一致。

## 复核和下一步

在仓库根目录复查时使用以下命令。校验清单对应本次版本，重编后 PDF 文件标识可能变化。

~~~sh
sha256sum -c --quiet docs/research/fast28-section2-20261228/merged.sha256
git apply --reverse --check docs/research/fast28-section2-20261228/applied.patch
python3 -B -S docs/research/fast28-section2-20261228/check.py
python3 -B -S docs/research/fast28-refresh-20261228/compare.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B docs/research/fast28-obs1-20261228/check.py
make -C paper verify
~~~

本次只复算存量数据。后续在系统模型中单列迁出读额度，固定候选集、维护量和资源，比较按页让读与按评分依赖调度时的吞吐、P99、缓冲占用和未完成维护。当前证据尚不能估计这类调度的收益。保留 G3 HOLD。
