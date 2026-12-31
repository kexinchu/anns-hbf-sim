# T214 · 合并引言存储对照和第一条观察

[论文主稿](../../../paper/main.pdf) · [LaTeX 入口](../../../paper/main.tex) · [实际改动逐行对照](applied.patch) · [修改前备份](before.tar.gz)

作者要求直接合并两个预览。后续修改以 paper/main.pdf 对应的 LaTeX 源文件为准，先检查主稿中的作者增量。T201 和 T213 的独立预览仅留作历史依据。

## 已写入的内容

- D1 在[引言末尾](../../../paper/sections/introduction.tex#L26)追加 [T201 的六句](../fast28-table1-20261228/sections/insert.tex)及[表 1](../../../paper/tables/storage.tex)。30M 模拟 HBF 读取的两次均值为 720 QPS 和 9.11 ms，NVMe 未通过两次复核。见[原始对照和说明](../fast28-table1-20261228/audit.md)。
- D2 在 [§2.1 末尾](../../../paper/sections/background.tex#L20)加入 [T213 V3.1](../fast28-obs1-20261228/v3/observation.tex)。图 1 直接引用作者 PDF，表 2 按 Recall@10 ≥95% 选点。[供数时间最高为 41.23%](../fast28-obs1-20261228/metrics.csv)。自动交叉引用使这里的表号由单项预览的 1 变为 2。
- D3–D4 使用 graphicx，两个预览中相同的两条文献仅加入一次。T201 旧补丁的 Makefile 行已过时，沿用当前 MAIN_SRC，增加表格和图片依赖。
- D5 保留主稿中参考文献另起一页的设置。第一轮排版中，一句实验设置被两张表隔开。在正文分支的导言区设置段首孤行惩罚后，该段完整排在表 2 下方。放在文档开始之后的测试未能消除孤行，未采用。主稿共三页，第一页为引言、图 1 和观察首段，第二页为两张表和余下正文，第三页为文献。

原双语稿、两份新增文字和表格逐字比对通过。两个实验的硬件、负载和 HBF 模型不同。[表 1](../../../experiments/laion-ivf-rabitq/scale256/cube_scale/README.md)使用 RTX 4060 Laptop、泊松到达和 20 µs 感测模型。[表 2](../../../experiments/E057_tuned-recall/README.md)使用 H200 级模拟、一次一批固定查询和 2 µs 感测模型。两表不能直接计算加速比。未更改实验、读刷新结论或独立证据页。

## 复核

写作者核对双语稿及合并范围。独立审阅人先读原稿和合并稿，再核对改动与最终排版。引言和 §2.1 在此次合并复核中的评分如下。评分限于两个增补段在合并后的呈现。

| 审阅版本 | 新意呈现 | 技术可靠性 | 清晰度 | 准确性 | 一致性 | 可读性 |
|---|---:|---:|---:|---:|---:|---:|
| 合并前 | 6 | 8 | 7 | 8 | 8 | 9 |
| 首次合并 | 9 | 9 | 9 | 9 | 9 | 8 |
| 写入主稿 | 9 | 9 | 9 | 9 | 9 | 9 |

复算了存储对照的 12 个格子、3 档召回和五种适配的 82 个配置。两份 PDF 的原始摘要通过。修改前的主稿可从当时的源文件重建。修改后正式构建与审阅通过的合并版仅 PDF 文档 ID 不同，三页文字与逐页渲染一致。10 条文献及图表引用解析成功，无越栏、缺字和未定义引用。保留模板的 breakurl、microtype 提示和文献 [8] 的两条词间距偏松提示，目视无越界。独立证据页在副本重建后文字和两页渲染与原件相同。

在仓库根目录复核此次合并时可运行以下命令。摘要清单记录同步时的文件，后续正文修订或重新生成 PDF 后摘要可能改变。

~~~sh
make -C paper verify
python3 -B -S docs/research/fast28-table1-20261228/check.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B docs/research/fast28-obs1-20261228/check.py
sha256sum -c docs/research/fast28-sync-20261228/merged.sha256
~~~
