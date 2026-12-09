# Layout 文件盘点：依赖和复现边界

2026-12-08。本次只读原资产，不连接远端，不执行搜索、GPU、构建或旧验收脚本。所有 pass/完成结论除下述静态检查外均是旧证据。目标路径统一为 `experiments/layout/<source>`；外部工件建议 `artifacts/layout/<source>`，只是建议位置，尚未搬运或发布。

<a id="layout"></a>
## CPU 布局与闭环候选扩展

入口：根目录 `prepare.py → runner.py/run_remote.sh`；`check_engine.py` 是小型参考对照；各主题 `optimize.py/build.py → evaluate.py → analyze.py/audit.py`。`trace_detail` 与 `static-rule-v1/trace-analysis` 提供插桩和反事实分析。冻结的 engine.cpp、engine_collect.cpp、engine_profile.cpp、engine_trace.cpp 均保留，不能按字节相同直接合并。

实际缺口（均核实当前代码预期位置缺失，不代表全磁盘或远端不存在）：

- `trace-page-layout-10m-2026-12-03/train.npy`、`validation.npy`、`test.npy`、`layout_graph_bnp.npz`、`layout_train_paths.npz` 与 `hbf-blockgraph-2026-11-24/graph.u32` 未在预期位置归档；原报告称完整训练轨迹与基础布局仍在 cloudsys02。输入元数据实际位于本地 `results/inputs.json`，脚本多读顶层 `inputs.json`，不能仅复制目录后直接运行。
- `/dev/shm/hbf_gemm25m_base.f32` 是远端官方 25M 前缀 backing，布局使用前 10M；本次未远端核实存在性。记录的前10M哈希为 `af8347fd44f8cb4ecd9112425c896c2fc296e5acf492ccf50b798ef02a583673`，graph.u32 为 `485a596441eaa1f517b64472cc7822076937f4b2a939db8c0c84d43e01f17d22`。需与 baselines 工作流的 25M 数据身份统一，不能用旧本地 10M 默默替换。
- 查询源 `/home/kec23008/ANNS-Data/Text2Image10M/query.train.2M.fbin` 与 `query.test.8M.fbin` 未在本范围归档。归档 split 的原始生成来源未认证，不能叫官方 benchmark 查询分布。独立GT必须针对真实10M前缀。
- cap_ablation 与 recall_gate 写死 `/dev/shm/kec23008_cap_ablation_20261203`、`/dev/shm/kec23008_recall_gate_20261203`；基础路径写死 `/home/kec23008/trace-page-layout-10m-2026-12-03`。部分对应结果已在本地各 `results/`，需要显式映射；不能因为路径不同就认定数据全丢失。
- recall_gate 依赖 cap_ablation 的 exact_old/exact_reserved 布局及 eval_queries 排重；两者依赖 budget_optimizer 的 engine_collect 与原训练状态。独立主题搬运不能断开这些依赖。
- Python 需要 NumPy；GT代码还需 GPU Faiss、CUDA；绘图需 Matplotlib。C++ shared libraries 需要按原编译选项重建，Linux .so 不可直接当 macOS 库。包版本须从旧 environment/provenance 记录补 pin，未提供完整锁文件。

可执行最小检查：本工作流 `python <本目录>/verify.py` 只重新核对文件覆盖、大小、SHA256与Python语法，不写原文件。未来在独立副本中构建 engine 后才能运行 `check_engine.py`；它可能写 correctness.json，禁止在此次只读源目录直接运行。真实10M复现必须先补齐数据、图与映射。

<a id="latency"></a>
## latency-v1/v2 条件模型

入口为各 `build.sh <SIM> <BUILD>`，继而小型事件/trace检查与 run_latency.py 或 run_tuning.py。v2 的 final_checks.py **会改写 CHECKS.json 和 STATUS.md**，此次没有运行。保留其历史输出但不称重新验收。

- 依赖 `$BUILD/eventlab-overlay/include`、`$SIM/vendor/HBXim/src`、`$BUILD/eventlab/libhbf_eventlab.a`、`$BUILD/libanns_hbm.a` 和 `online_hbm.hpp`。仓库已有 vendor/HBXim 和 build 库，不是全缺；但版本身份不闭合。
- `latency-v2/provenance.json` 的 simulator_head 查询失败（导出源码无 .git）；远端库来自 `/tmp/anns-cagra-closure-20261202/build`。记录 libhbf_eventlab.a 哈希 `350fbc6c17a8f7cd5346fc02ad114510647e52c0bef78b1f936fc4132f955c8e`，libanns_hbm.a `d91f2e8ae8c61e2fda478a56b7b7c53da739763dbb1896e8d24db770de5182e3`。
- 本地 `anns-hbf-sim/page-candidate-small/build` 两库哈希分别 `0fadc85f103d823b620be951044ae570038d121c80a9c693cd194db1a4e536de`、`0d95b7e04ae7ab30c374884ea465f01276481872118d9555cb987b93a52301b5`，均不匹配。平台差异也可造成二进制不同，不能由此断言源码错误；总集成需追回对应源码版本/构建环境，不以当前库冒充测量库。
- GPU阶段记录 nvcc12.4、Ubuntu GCC11.4；最终 replay/trace_engine.so 与 local-bin 的 macOS 早期版本用途不同，全部二进制保留外部资产。
- `/dev/shm/trace-page-layout-latency-20261203` 与 `/dev/shm/trace-page-layout-latency-v2-20261204` 为易失目录；已有 data_snapshot.tgz、event_evidence.tgz、final_evidence.tgz 持久副本。本次只读取 tar 成员列表，未解包；清单在 checks.json，不能把包内成员当成本地散文件重复纳入 manifest。
- v2 `preliminary.tgz` 含修正前 A-cache 评分计数；initial_two_worker_incomplete 和 v1 timing_initial_fixture_failed 不进入默认结果。NVRTC首次失败与后续 nvcc成功分开；机器日志与所有压缩包均作为外部资产，保留失效状态。

<a id="blockgraph"></a>
## Blockgraph

入口：build.py / pack.py / pq.py 构造，test_frozen.py blockpq 2048 与 NATIVE_INDEX=native_mips16.idx 的 native_test.py 测试；summarize.py/sensitivity.py 复核模型。此处列旧入口，未运行。

- **历史源码哈希不符**：gpu.cu 记录 `c8f2683a19e507139e39730547c8415485771a4367c269e1acea034b01f36d0b`，现文件为 `c31bff1bcbbda00eade59412435ce6b708996a58a6500c1b6f314e306967269e`，与 gpu_tensor.cu 字节相同。manifest 标 review-required；不可覆盖，也不能声称当前源码完整复现已测路径。
- 历史 sha256.json 指定 queries.npy、gt.npz、order.u32、inverse.u32 均缺于当前本地实验目录。另缺 graph.u32、native_mips16.idx、PQ/centroid数据及原始 trace_*、answers_*；需从 `cloudsys02:/home/kec23008/hbf-blockgraph-2026-11-24` 核实取回。远端是否仍存在尚未知。
- backing 为 `/dev/shm/hbf_block10m.bf16`、`hbf_block10m.pages`；同样易失。不可假设能凭结果 JSON 重建相同图与索引。
- `test_frozen.py/native_test.py/sensitivity.py` 导入 `/home/kec23008/hbf-gemm-sense-2026-11-23/model.py` 的 Bank。本地对应源文件确实存在，归 baselines 工作流，应建立跨主题映射而非重复接管。
- controller.so、gemm.so、gemm_tensor.so 缺本地可执行库。gemm.cu 同时含 gemm 与 gemm_m，因此不能因没有 gemm_tensor.cu 就认定 Tensor 源码缺失；但需追回原构建命令和源码哈希关系。运行依赖 CuPy、cuVS26.02、pylibraft、Faiss GPU、CUDA/cuBLAS，完整环境锁尚未建立。
- 旧 native.py 默认 native_mips26.idx 是不支持搜索核的版本；有效复现必须显式 NATIVE_INDEX=native_mips16.idx。degree32超预算、PQ26不支持、R2048超top-k限制是历史失败，不能当最终配置。
- block_ncu_all.csv 实际是 ERR_NVGPUCTRPERM 错误文本，未采集任何核计数；保留为 archive-invalid，不能作为Tensor利用率数据。

## 三档复现状态与总集成事项

1. 当前即可执行：manifest 文件存在/哈希/语法/覆盖检查；旧JSON与摘要阅读。这不是算法验收。
2. 依赖现有远端数据和重映射：CPU布局、静态规则、cap/recall/budget闭环计算；必须先确认远端数据、布局、训练状态。
3. 当前只可审阅历史证据：blockgraph测量源码身份、latency历史模拟器版本未闭合；现有报告可审阅，不能宣称精确复现。GPU阶段校准不等于物理HBF或完整GPU搜索校准。

总集成负责恢复上述版本和工件来源、关联 baselines/model.py、记录第三方HBXim许可证、针对精选结果处理.gitignore、审核私密数据/许可证后发布。所有 .log/.stderr/.err 和二进制默认 external-artifact（遵从 CONTRIBUTING.md）；小型必要逐查询 NPZ 是用户明确允许的审计数据，不等同可执行二进制。外部资产位置 pending。无须为本次盘点阻塞；这些缺口阻塞的是完整复现声明。
