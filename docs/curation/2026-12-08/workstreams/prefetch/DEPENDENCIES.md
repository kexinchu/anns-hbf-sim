# Prefetch 依赖核查（2026-12-08）

本轮只审阅本地历史证据、读取文件及归档目录、计算 SHA256 和解析 Python 语法；没有重新验收 GPU、搜索正确性、HBXim 校准或旧性能结果。没有联系远端。完整引用位置见 dependency-references.json，归档内部路径见 archive-members.json；归档成员仅读 header，没有逐成员解压哈希。

## 已定位与仍缺的内容

- v9/v10 的 `model-source/` 各保存 hbf_device.cpp/.hpp、hbm_device.cpp/.hpp、server-hbm128-hbf512.cfg 和 local-source-manifest.json。它们是冻结片段，不是完整 HBXim checkout、EventLab overlay 或可独立重建的依赖闭包。总集成需核对当前仓库版本及上游许可，不可静默用最新源码替换。
- v11 的 `hbf_device.o` 本地存在，实算 SHA256 为 `a98443ea56647a28900712a0c71accd284919fed494b79afc3e69540b2ea4a2e`，与 v23/INPUT_MANIFEST.json 所记录远端对象一致。保留为外部工件，不能提交普通 Git，也不能单凭对象一致认定所有库及源码均同版。
- v23 与 tree-bound 的 build.sh 均引用 `/tmp/anns-cagra-closure-20261202/build/eventlab/libhbf_eventlab.a`、`build/libanns_hbm.a`、eventlab-overlay/include、SIM/src、SIM/vendor/HBXim/src，另链接 `/dev/shm/hbf-batch8-v11-20261204/hbf_device.o` 和当前目录 libbackend.so。所分配目录中没有完整冻结库源码闭包。v23 INPUT_MANIFEST.json 记录两个静态库 SHA256 分别为 `350fbc6c17a8f7cd5346fc02ad114510647e52c0bef78b1f936fc4132f955c8e` 与 `d91f2e8ae8c61e2fda478a56b7b7c53da739763dbb1896e8d24db770de5182e3`；这些是旧记录，不是本轮远端实算。
- CUDA nvcc sm_86、`--fmad=false`、C++17/C++20、Faiss GPU BlockSelect 头文件来自 `/home/kec23008/hbf-official-topk-2026-11-20/faiss-src`。native-v2/SOURCES.md 记录 Faiss commit `6ccfd5f9be2283ebc037564bb45c6ba63b71e96a` 及 Select.cuh 哈希；本轮没有核验远端 checkout 完整性。NumPy、scikit-learn/joblib 训练依赖及编译环境需按各 ENVIRONMENT/provenance 文件恢复，不能只凭现有 Python 可解析宣称可运行。
- 数据依赖：`/home/kec23008/hbf-blockgraph-2026-11-24/{graph,order,inverse}.u32`，`/dev/shm/hbf_gemm25m_base.f32` 的前10M行，D200 FP32；v23 INPUT_MANIFEST 明确向量只哈希 8,000,000,000 bytes，不代表整个25M文件。完整源图/向量不在本范围的直接文件中。旧 queries.f32/gt.u32 有多份小型冻结副本，均列外部工件且逐文件哈希，不能将其误认成新 q5000..5031 输入。
- 新查询引用 `/dev/shm/hbf-page-paths-10k-v21-20261207/queries.f32`（10176行，8140800 bytes，记录 SHA256 `72fb563a01032040f9cf0fb5659ea0afe4004882f6a2768cdb6b1d9bac6ea084`）。v21 `paths.bin` 位于 results.tgz 内；v22 的 features/predictions/timed metadata 以及 v23、tree-bound 完整 ledger 多数也只在归档内，不应因未直接展开而认定丢失。确切成员列表见 archive-members.json。
- retry-v4/RESULTS.md 明确新增大型 traces.jsonl 尚未完整取回，唯一记录路径 `/dev/shm/hbf-related-pages-retry-v4-20261203`；outputs.sha256 仅记录旧 hash，不能代替实际文件。optimized-v4/raw_artifacts.tar.gz 是同语义旧归档，不是该新增运行的无损替代。
- tree-bound 保存 BACKEND_PROVENANCE.json、backend.h、cosim_hbxim.cpp，却没有独立 build_gpu.sh；依赖冻结原 backend 而非本目录完整 CUDA 构建闭包。需从其来源/RAW 内核对并恢复完全相同版本。
- exclusions.json 记录绝对远端符号链接及本机可达状态。迁移不能解引用成意外当前版本，也不能原样留下不可达链接而称已复现。

## 复现分级与入口

1. **可在当前本地做的静态核查**：manifest 的存在/大小/hash核验、Python AST、归档 header 列表。static-checks.json 是本轮实际结果。纯分析脚本中仍常有硬编码远端路径；没有将“语法可解析”升级为分析可运行。
2. **依赖原远端数据/冻结运行环境**：v9/v10 RUN_COMMANDS.md；v17 `build_final.sh` → `run_final.py`；v18 `build_final.sh` → `run_v18.py` → `postcheck.sh`；v20 `build.sh` → `run_v20.py` → `postcheck.py`；v23 REPRODUCE.md 的 GT/quality_replay、build_gpu、run_v23、postcheck、collect 顺序。先在新目录恢复依赖再运行；本轮未执行这些入口。v20 要求 backend 与 v18 字节相同。
3. **目前只可审阅历史证据**：v22 离线预测及基线窗口（没有新策略性能），tree-bound 固定检查点乐观回放（不是在线模型或普遍上界），retry-v4 未取回 trace，所有已失效/被替代/未执行版本。恢复数据及库后可重新审计，不据已有 ACCEPTED 标记宣称本轮通过。

最小非 GPU 核查（从 Ongoing-Idea 根执行，不修改源文件）：

```sh
python3 - <<'PY'
import json,hashlib
from pathlib import Path
m=Path('anns-hbf-sim/docs/curation/2026-12-08/workstreams/prefetch/manifest.jsonl')
for line in m.open():
    r=json.loads(line); p=Path(r['source'])
    assert p.is_file() and not p.is_symlink() and p.stat().st_size==r['bytes'],r['source']
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    assert h.hexdigest()==r['sha256'],r['source']
print('all source files match')
PY
```

## 总集成需处理

恢复并 pin 完整 HBXim/EventLab/HBM/Faiss 依赖与许可；查找远端 tmpfs 尚存内容并保存持久 artifact；核对归档内成员而非重复拷贝原始结果；修 build 脚本与 symlink 后另做最小构建/质量检查；为精选 JSON/报告调整 ignore。大工件 artifact_target 只是建议路径，本轮未复制、未发布，不能当已可下载地址。原始日志/二进制/数据不进普通 Git。恢复新的 source 闭包前不能承诺独立复现性能。

## 归档目录核实补充

11个压缩包目录均读取成功。v21 results.tgz 确有 paths.bin；v23 results.tgz 确有最终 libbackend.so 与 beam128-build、linear-rank-initial、serial-initial 的独立 backend 副本。tree-bound RAW.tar.gz 中未发现 libbackend.so；因此其冻结 backend 仍要按 BACKEND_PROVENANCE.json 对应来源恢复。三个后期结果归档均未发现 queries.f32；新查询仍为外部依赖。本结论来自成员名核查，未逐成员哈希。
