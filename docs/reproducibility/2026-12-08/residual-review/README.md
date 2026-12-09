# 待审区实质清理：2026-12-08

已完成，非仅搬移。原待审区共 10,083 个条目、3,001,617,103 逻辑字节。

| 处理 | 条目数 | 逻辑字节 |
|---|---:|---:|
| 实际删除可重建产物、缓存、重复 donor/生成源码 | 7,361 | 2,793,690,361 |
| 历史测试输入、输出、失败/状态证据 | 1,619 | 157,177,821 |
| 构建选项、链接/依赖/测试命令、编译器诊断 | 954 | 2,326,807 |
| 尚未解决，原地保留 | 149 | 48,422,114 |

这是逻辑文件大小，不是 APFS 实际释放空间测量。每个删除/迁移条目执行前验证 SHA256；迁移目标有冲突则停止；完成后重新核对保留目标 SHA256、删除路径不存在。见 [plan.json](plan.json)、[journal.jsonl](journal.jsonl)、[result.json](result.json)。

## 有用内容的位置

- ABC 实验中发现的 3 份独有历史实现已进入 `experiments/baselines/hbf-abc-experiment-design-2026-11-24/execution/model/recovered-overlay/`，包含源代码、214 文件快照哈希清单和恢复说明。它们不替换当前模拟器实现。
- 1,619 份历史证据进入 `artifacts/research/<原实验相对路径>`；包括旧测试输入、结果、失败记录和完成标记。完成标记仅是历史记录，不能作为本轮通过证据。
- 954 份小型构建记录进入 `artifacts/build-recipes/<原实验相对路径>`。这些不是可直接使用的旧 build 目录；保留它们是为了查明旧编译选项和测试命令。
- 本轮构建/测试日志和操作脚本在 `artifacts/validation/residual-review-20261208/`，日志哈希见 [validation-log-manifest.json](validation-log-manifest.json)。`artifacts/` 仍为本地忽略目录，不会因提交这份审计就自动出现在 GitHub clone 中。

## 实际执行的重建验证

| 源码 / 构建 | 验证结果 | 边界 |
|---|---|---|
| 归档的 2026-11-22 simulator core | 全目标编译；6/6 CTest | 历史 core 契约测试 |
| 固定版本 EventLab upstream | 全目标编译；7/7 代表性测试 | 没有执行全部 512 个测试 |
| 历史 core 生成的 EventLab overlay | 全目标编译；7/7 代表性测试 | 非完整 upstream 测试集 |
| 固定版本 HBXim | 全目标编译 | 本轮未额外做其功能测试 |
| simulator commit `adfda06b5078a4c9ae853ff1527d54315ac707f7` | 8 个对应根目标编译；8/8 选定 CTest | 对应 dependency-validation 记录的版本 |
| ABC 历史 overlay（adfda06 基础 + 3 文件差异） | 214 文件逐字节一致；Release 全目标编译 | 未据此推断 ABC 根程序的源码版本 |

重建使用 Apple 本机 C++ 工具链和 CMake 4.5.1；不是 A6000 搜索实验。配置见 [rebuild-configurations.json](rebuild-configurations.json)。旧 build-reviewed/build-release-check 的 212 文件 overlay、dependency-validation 的 214 文件 overlay 均与重新生成结果逐字节一致。这里“可重建”指可由保留的源码/依赖重新生成对应目标，不声称旧二进制 bit-identical，也不声称复现旧 GPU 延迟。

4 个重复 donor 的 HEAD 与正式 `vendor/` 固定版本一致，每个非 .git 普通文件哈希一致，未发现需要保留的不同本地分支，才删除旧 checkout。125 份 Python 缓存通过对应 Python 3.13/3.14 解释器比较重新编译 code object 相等后删除；另删除 1 份 Finder 缓存。

## 仍不能删除

详见 [逐文件原因清单](UNRESOLVED.md)：

- 85 个旧二进制/对象文件：build-loop 和 ABC 根构建等尚无匹配的重建目标或完整源码版本依据。不能仅凭文件名/源文件路径证明可重建。
- 29 份 Python 缓存：源码缺失或 code object 不一致，可能是历史实现或编译器差异，尚不能确认。
- 6 份 Python 3.12 缓存：没有匹配解释器，尚未验证与现存源码的等价性。
- 29 个旧相对符号链接：关联 B1/B8 控制组的程序、查询、GT 和配置；迁移后的目标/版本关系尚未独立核实。

删除部分旧构建脚手架后，残留旧二进制不是可增量编译的目录；需要重新建立其来源闭包。没有为了清空目录而删除这些不确定条目。

## 后续更新：Release 与第二轮复核

本页记录第一轮处理。保留证据已纳入 [Release 恢复包与第二轮复核](../residual-release/README.md)，不再只留本地。最新残留判断以第二轮清单和执行结果为准。
