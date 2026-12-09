# 基线工作流：依赖缺口与复现边界

2026-12-08。本次只核查本地文件、字节数、SHA256和静态语法，审阅旧报告；未重新验收任何实验，未访问远端、未运行 GPU、未导入实验模块、未重建库。历史报告中的 PASS 不等于本次验收。`dependency-references.jsonl` 是从源码/文档提取的绝对路径及本机存在性记录：带变量/模板或文档标点的记录需要人工解释；本地不存在不证明远端丢失。

## 三档复现能力

1. **当前本地代码可做最小静态检查**：本清单生成器、Python AST解析、manifest存在性/大小/哈希验证。代码可读不代表运行依赖齐全。`static-checks.json` 给出实际执行的 AST 结果；没有把能解析声明为能运行。
2. **依赖现有远端环境与数据**：25M、32M、nav-residency、ABC、decode、native/cuVS以及真实NVMe实验的完整运行。需要恢复被冻结的具体环境、数据、索引、GT、库和工作目录；部分本地只保留精简汇总。
3. **只能审阅历史证据或设计**：DINO 部署筛查、BIGANN 未闭合的全驻留前沿、无效 query-offset 排名、被干扰的 Gate1 原生异步计时、未校准 HBF 参数下的结论。不能通过搬运文件升级为已复现结果。

## 已确认的具体缺口与跨工作流依赖

| 入口/证据 | 已核查事实 | 总集成需处理 |
|---|---|---|
| `hbf-gemm-25m-2026-11-23/benchmark.py` | 本地有 benchmark/prepare/download/analyze/selftest/driver；运行入口读取 `prepare_complete.json`、`index.npz`、`gt25m.npz`，三者在该目录不存在。引用 `../hbf-cutlass-2026-11-19/kernels.cu` 也不在本地预期路径。`../hbf-gemm-issue-2026-11-20/libcache.so` 与 `../hbf-official-topk-2026-11-20/libdirect.so` 本地存在。 | GPU工作流协同查找 kernels.cu 的冻结版本与 official-topk 源码；外部登记两库及编译环境；从远端取回准备manifest和数据身份，不以当前新编译二进制冒充旧测量版本。 |
| `hbf-nav-budget2g-2026-12-03/cuvs-support/build_native.sh` | 脚本要求 cloudsys01，输入目录 `/home/kec23008/hbf-nav-budget2g-2026-12-03/native-bridge`；本地没有 native-bridge，但有 `cuvs-support/offline_builder.cpp` 和多个 serve bridge 源码。 | 属于路径映射缺口，不是源码完全丢失。先核对冻结SHA，再参数化路径；保留26.10库与26.02历史兼容边界，不能静默升级。 |
| 同目录32M数据 | `ASSETS_AND_CUVS.md` 记录 `/dev/shm/hbf-nav-budget2g-kec23008-20261203/laion32m.fbin` 65,536,000,008B，SHA a2a7136cd2995ea58d3ee18c1e8dbf379e7300e373f2ea4731bab297803d7b4b；FP16文件32,768,000,008B，SHA 5b542c81da87071ee59c3d8bd1d67c194b0b07396fdf817f0a714a7af57b7917。 | 这里只核查文档记录，未读取远端文件验证这两个SHA。登记官方分片与下载manifest、GT、索引/codebooks、查询划分；核实持久归档是否覆盖全部输入。 |
| 32M 1792MiB测试 | `MEASURED_CAPACITY_1792.md` 记录 `/home/kec23008/hbf-nav-budget2g-persistent-2026-12-04-004` 持久归档；正式 IVF 原始目录是 `/dev/shm/hbf-nav-budget2g-kec23008-20261203/shared-ip48-test48-001/`。 | 不能把一个测试的归档存在说明外推到所有IVF/GT/trace。核对每一工件的归档manifest和解压SHA；tmpfs不是唯一定位。 |
| `hbf-decode-gemm-2026-11-23/build.py` | 固定远端 miniconda `gpu-anns`、CUTLASS v3.9.2 include、nvcc sm_86；链接 cuVS/RAFT/RMM/rapids_logger。 | 保存编译命令和依赖版本/许可证，不提交第三方checkout；本地源码生成器与生成的冻结源码均保留。 |
| `hbf-cuvs-full-ivf-2026-11-20/bench.py` | 绝对 sys.path 指向远端 `hbf-official-topk-2026-11-20`，`from accepted import *`；还加载 `libbridge.so`。 | 跨GPU工作流保存 accepted.py 所有传递依赖；先参数化绝对路径再检查入口；不能仅复制此目录声称独立可运行。 |
| ABC六格与 dependency-validation | 六格 `execution/model/hbf_model.py` 是独立条件模型；`hbf-dependency-validation-2026-12-02/audit_existing.py` 读取六格 `execution/shared/native-formal-v1/P3-quality4096/` 的冻结证据。 | 保留原实验相对结构；迁移后旧 `../anns-hbf-sim` 和绝对路径需重写/配置。EventLab/OCP功能PASS不能传递给ABC模型。 |
| HNSW / BC / BIGANN | HNSW报告明确使用HBF条件回放；BC是原生 Starling/Octopus/主机消融与 controller 必要性，不是 BrowseComp。BIGANN是后续 native-anns/IVF 的输入/先前基线背景。 | 保留协议、冻结源码、报告、精简审核和索引身份；大索引/trace/运行集合外置。第三方源码checkout只保留定位、版本、补丁与许可说明，遵守CONTRIBUTING。 |
| DINO | 只有有限部署协议/容量与条件上界证据；文档明确没有建立合格本地多盘数据与开放到达测试。 | 作为未完成筛查/边界材料，不能放入已完成性能对照表。 |

## 可执行最小检查（不触发实验）

从 Ongoing-Idea 根目录执行：

```sh
python3 anns-hbf-sim/docs/curation/2026-12-08/workstreams/baselines/verify_manifest.py
```

该检查只读源文件，核对唯一源/目标、实际文件、大小与SHA256；不创建pycache、不导入CuPy、不接触GPU。完整清单可由同目录 `curate.py` 重新生成，但它会覆盖本工作流的机器生成文件；手工分类补充应先保存。shell脚本执行、`--help` 或import也可能触发顶层GPU初始化，不能拿它们充当无副作用检查。

## 仍需总集成处理

- 原相对路径必须保留；跨 `experiments/gpu-execution` / `baselines` 的依赖不会自然保持旧兄弟路径有效。先建立明确路径映射，再改入口；本任务未修改源。
- 源码重复不是可删依据；每个冻结副本保留SHA及来源。构建目录被跳过，但可能含唯一补丁/生成源码，需按运行manifest补回必要源而不是提交整个build。
- 原始机器日志、profile、二进制和压缩包全部按外部工件；目标 `artifacts/baselines/...` 是建议，尚未复制、发布或验证下载地址。
- `anns-smalln-pipeline-*` 和 `gpu-rabitq-*` 不在下发GPU排除前缀中，故本工作流已逐文件登记；总集成可调整主题归属，但不能遗漏/重复搬运。顶层.md仍属总集成。
- 对正式性能表仍须审查每行质量、计时、数据身份和预算；本次AST和hash检查不解决硬件校准、跨版本数值一致性或历史测量偏差。
