# HBF-ANNS 统一整合与验收记录

状态：文件整合、完整性、完整CPU测试与提交集隔离检查完成。Git发布采用主题提交与PR，不自动合并main。

五个工作流只写盘点清单，统一复制和Git操作由总集成执行。共94个顶层来源、45,564条文件记录；45,532份保留文件复制/原位校验通过；32份可再生产物保留原处，未删除任何原文件。

- Git候选：8,909份，原始逻辑大小170,713,705 bytes，含仓库已有文件，不等于新增文件数。
- 本地外部工件：36,623份，30,257,030,261 bytes。优先使用APFS写时复制，保留原来源；原始日志、数据、二进制、profile和归档不新加入普通Git。尚未发布外部下载资源。
- 统一清单：`manifests/research-assets.jsonl`；保留每条source、target、SHA256、状态、原因、依赖和owner。所有源/目标复制哈希在迁入时校验，Git候选另由verify_assets.py复核8,909/8,909，无错误。
- README、.gitignore、第三方notice及CI workflow的原版本保存于本地artifacts/curation-originals；清单同时记录原hash与整合后的hash。其他冻结代码/报告不改写。
- HBXim历史源码片段附MIT许可证和来源说明。4条待审查文件作为本地工件保留，未作为新Git源码发布；不更改原有第三方权利。

## 本次实际执行

1. 五组逐文件盘点与SHA256、静态Python语法检查；core组5项小型CPU契约通过。
2. 新建build-curation-20261208，以CMake 4.5.1、Debug、BUILD_TESTING=ON完整编译成功。使用现有与pins匹配的本地donor checkout；不是重新联网下载依赖的验证。
3. 完整113/113项CTest通过，总耗时986.29秒；最后的帧调度矩阵911.53秒。配置使用默认ON索引，未额外重复CHECK矩阵或整个GitHub CI工作流。详见CTEST.json。
4. 页布局冻结源码在隔离目录重编译：384项独立参考对照、8个穷举环查询通过。只使用小型整数fixture，不是10M或GPU性能复现。
5. Git候选完整性、常见凭据格式检查通过。该文本扫描不等于完整数据授权审查。
6. 从实际Git index导出隔离目录，13项新增CPU契约通过：使用隔离目录中的脚本/数据与刚构建的同源二进制，没有提供原工作区数据或vendor/artifacts符号链接。不是重新下载依赖并在另一硬件重编译的验证。没有执行新的GPU性能实验或宣称硬件校准通过。

## 仍存在的复现边界

- 完整GPU研究依赖原始数据、冻结图/布局、GT、CuPy/cuVS/Faiss/CUDA环境及远端工件映射；各工作流DEPENDENCIES.md明确区分“路径需适配”与“文件缺失”。
- 历史EventLab/HBXim静态库版本闭包尚未完全还原；当前macOS库不能冒充历史Linux测量库。
- blockgraph的gpu.cu与历史记录hash冲突，保留待核对；部分stage/retry trace只记录远端tmpfs路径，存续未确认。
- 全局.Git ignore不再误收artifacts；原仓库已经跟踪且被CI使用的历史原始证据保持原位，没有破坏原测试依赖。
- 历史报告保留旧绝对路径与原始文字；当前定位使用RESEARCH_ASSETS.md和统一manifest。未把历史PASS当成本次重跑。

发布将采用已有研究分支上的分组提交和PR；不自动合并main。GitHub CI状态与本地检查分别报告。

## 格式与内容保真

冻结实验源码、历史表格和研究笔记保持原字节，包括原有尾随空白；全量diff --check因此仍报告历史空白问题，不对它宣称通过。新增整理工具、目录索引及本次实际修改文件的定向diff --check通过。禁止为使格式检查变绿而改写冻结证据及其SHA。

提交集隔离目录中的8,909份候选文件另行验证，0缺失/0哈希不一致（PACKAGED_INTEGRITY.json）。目录索引22个相对文件链接全部存在。原第三方checkout HEAD与pins全部匹配且无tracked修改。

## 已补齐的CPU依赖声明

新增requirements-cpu.txt（NumPy 2.4.3），README复现命令与GitHub CI显式安装，CI选用Python 3.13。原NumPy只出现在可选Faiss环境中，新CPU契约原先会依赖本机已有包。独立venv仅安装该CPU依赖后，隔离提交集的13项新增契约再次全部通过（CPU_ENV_CONTRACTS.json）。这不改变CUDA代码或历史实验结果。
