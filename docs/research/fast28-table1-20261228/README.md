# FAST ’28 · 表 1 与 HBF 的适用条件

[中英逐句审阅 PDF](review.pdf) · [英文双栏预览](preview.pdf) · [逐句修改](changes.md) · [实验依据](audit.md) · [独立审阅](review.md) · [原始提案补丁](proposal.patch)

**T201 已由 [T214](../fast28-sync-20261228/README.md) 合并至[主稿](../../../paper/main.pdf)。** 本轮仅增加一张表和引言末段。30M 的数据与索引放不进这台机器的显存和主存，实测 NVMe 未通过复核。模拟 HBF 读取的配置同时满足容量、完成速率和平均响应时间条件。较小规模时，1M 的全显存路径和 10M 的主存路径各自吞吐更高。

[截图转录](supplied.csv)保持原值，已同步的[表格](tables/storage.tex)有三处对齐现有记录的改动。10M HBF 为 5,888 / 9.60，30M HBF 为 720 / 9.11，30M NVMe 为未通过复核。采用 [scale256 协议](../../../experiments/laion-ivf-rabitq/scale256/figure/strong_method.md)中两条独立轨迹的平均完成速率与平均响应时间，不混用单次值和两次均值。没有新实验或硬件占用。

## 版本与验证

[指定仓库](https://github.com/kexinchu/paper-writing-skills/tree/f4be505eb8f75c6fb3b9e51dc3dc6102d779b862)从 `7fc3c176` 更新到 `f4be505e`。已将 8 项变更的写作技能备份至 `~/.codex/skill-backups/paper-writing-skills-7fc3c176-20261228/` 并更新到 `~/.codex/skills/`，两项绘图技能内容相同。10 个目录已逐文件比对。写作采用新版 academic-writing、systems-paper-intro、systems-paper-evaluation。

以下为历史提案的检查记录。原始基线摘要及旧补丁只对应当时的工作区。合并后的复核见 [T214](../fast28-sync-20261228/README.md)。

```sh
D=docs/research/fast28-table1-20261228
sha256sum --quiet -c "$D/paper-before.sha256"
sha256sum --quiet -c "$D/sources.sha256"
sha256sum --quiet -c "$D/reviewed.sha256"
python3 -B -S "$D/check.py"
git apply --check "$D/proposal.patch"
```

已在隔离副本应用补丁并用 TeX Live 2023、BibTeX 和 `make -C paper -B main.pdf` 重建。两份 PDF 文件标识不同，去除该标识后字节一致，两页文字和渲染图也一致。Letter 双栏、匿名、字体全部嵌入，无溢出、缺字、未解析引用或缺失文献。新增 LAION 书目的长作者列表有一条词间距偏松的提示，人工检查无越界或遮挡。双语审阅 PDF 单独排版，不进入论文。

后续修改从 [paper/main.tex](../../../paper/main.tex) 及其引用文件开始。保留本目录的单项预览和评审记录供追溯。
