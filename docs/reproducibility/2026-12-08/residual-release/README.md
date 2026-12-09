# 原始证据 Release 恢复与第二轮残留复核

> 最新状态：用户要求清理本地残留后，以下 114 个工件的本地副本已删除，待审目录已移除。原始字节仍保存在已验证的 GitHub Release；“来源未解决”指历史源码依据未核实，不再表示本地保留。见 [清理结果](local-residual-removal.json) 和 [逐文件日志](local-residual-removal.jsonl)。

本包覆盖上一轮待审区审查保留的全部 1,619 份实验证据、954 份构建记录，以及验证日志、29 个历史链接的实际目标和仍未解决的历史工件。它不是整个 `artifacts/research/` 的全量备份；其他已发布的冻结实验输入继续使用原下载脚本和清单。

Release: https://github.com/kexinchu/anns-hbf-sim/releases/tag/repro-inputs-20261208

- 附件：`residual-evidence-20261208-v1.tar.gz`
- 压缩大小：26,854,425 字节；恢复的普通文件：2,743 个、242,717,076 字节。
- SHA256：`d7b87bd6849b994c3eea42c24c8e4cb5a954ff08fe343f99ca92831ebb84d39f`
- 另按明确映射重建 29 个相对链接；tar 包本身不携带链接。
- 正式清单：`manifests/residual-evidence-20261208.json`。每个成员含路径、大小、SHA256、权限和类别，链接包含原始文字、归档后的目标路径及哈希。

## 从新 clone 恢复

该增量目前在 `codex/fresh-clone-reproducibility` / PR #2，合并前需明确检出该分支。

```sh
git clone --branch codex/fresh-clone-reproducibility https://github.com/kexinchu/anns-hbf-sim.git
cd anns-hbf-sim
python3 scripts/curation/fetch_residual_evidence.py --out artifacts/restored-residual-evidence
```

只需 Python 标准库，不依赖原机器、子模块、GPU 或本地输入文件。目标目录必须不存在。恢复后目录内有 `artifacts/research/`、`artifacts/build-recipes/`、`artifacts/validation/`、少量 `experiments/` 链接目标和 `artifacts/sibling-residuals-20261208/` 未解决工件，不覆盖现有工作树。

下载脚本先验证包大小/哈希，再逐文件验证完整成员集合、大小和哈希；拒绝路径逃逸、重复/意外成员、归档内链接、缺失目标和覆盖已有输出。全部验证通过才发布输出；29 个链接的实际解引用内容也必须匹配目标哈希。已下载附件可使用 `--archive /path/to/residual-evidence-20261208-v1.tar.gz` 离线恢复。

11 个成功/负例测试覆盖哈希错误、缺失成员、重复成员、意外成员、链接与路径边界、已有输出保护：

```sh
python3 tests/test_residual_restore.py
```

恢复历史输入/日志不等于重新执行旧搜索或确认延迟；未知来源的二进制只作为历史工件保存，下载过程中不会执行。

## 149 个残留条目的复核依据

见 [second-review.json](second-review.json)，逐条保留原哈希、判断与证据。

- **6 份缓存可重建**：匹配 Python 3.12/3.14，扫描归档中同名源文件并尝试 optimize=0/1/2，得到完整 code object 相等；保留确切源码路径、哈希和优化级别。未通过移除行号或常量来制造等价。
- **29 个链接可恢复**：按原相对位置解析目标，验证正式归档文件与原 `research-assets.jsonl` SHA256 一致；目标本体和链接映射一起发布。恢复后的链接适配新目录结构，原始链接文字另存。
- **29 份缓存仍不能证明可重建**：同名源码及三个优化级别未产生完整一致的 code object，具体差异字段和检查数量逐项记录。此轮已覆盖 Python 3.12，不再以缺解释器为理由。
- **85 个旧二进制/对象仍保留**：4 个来自历史 build-loop、81 个来自 ABC 根构建；编译/链接记录能说明设置，但不能证明当时源码内容。未找到同哈希的正式归档副本，尚无完整历史源码闭包。ABC overlay 的重建成功不能替代这些根目标的版本证明。每项列出已找到的 recipe 路径和哈希。

后两类共 114 个条目也纳入 Release 作为保守备份，仍留在待审区，不把“上传成功”当作可重建证明。

## 已完成的独立验证与清理

从 GitHub 独立 clone `05ad9d29eb40590acd3145d42600221d20e092ff`，由脚本从 Release URL 下载（未传 `--archive`，无本地输入回退）：2,743 个文件、29 个链接全部通过校验；11/11 完整性测试通过。删除缓存前还用对应解释器重新编译新 clone 中的确切源码，与原缓存比较相等。随后删除 6 份缓存和 29 个待审旧链接，在正式证据目录重建 29 个已解析的链接。剩余 114 个普通文件、48,325,263 字节，未删除。

[验证结果](fresh-clone-result.json)、[操作日志](cleanup-journal.jsonl)、[最新逐文件缺口](UNRESOLVED.md)。
