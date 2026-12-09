# GPU 执行资产依赖与复现边界

日期：2026-12-08。本次仅本地只读检查旧证据、逐文件 SHA256、Python AST 解析；没有运行原脚本、导入 CuPy、编译、连接远端或重新验收 GPU 结果。`dependency-references.json` 提供脚本/报告中的绝对路径及行号，属于字面引用审计，不是完整动态依赖解析；`local_literal_exists=false` 不能解释为远端文件已经丢失。

## 三档可复现性

| 档位 | 实际可做事项 | 边界 |
|---|---|---|
| 当前文件即可检查 | manifest 的存在、大小、哈希；Python AST；读取保存的报告、汇总、正确性门控、源码 | 不调用原 benchmark；并未证明实验仍可直接运行 |
| 依赖远端数据与环境 | resident/pageflow、scorepaths、multiwarp、CTA/batch、CUTLASS/top-k、动态 CAGRA 和 BIGANN | 需恢复准确数据、路径、第三方版本和 CUDA 环境；不能声称 clone 后即可复现 |
| 当前只可审阅历史证据 | CAGRA stage 的性能表和 profile（本地只有9个源码/报告文件）；被替代 pageflow 根目录、scorepaths final_common；失败 profile/build | 原始证据缺失或明确被替代；保留来源，不能作为默认有效性能表 |

## 已核实的缺口和可用替代位置

1. **Pageflow/resident 完整后端**。`single-query-pageflow-20261207/final/run.py` 硬编码 `/home/kec23008/trace-page-layout-10m-2026-12-03`，读取 `inputs.json`、`layout_train_paths.npz`、`layout_graph_bnp.npz`，以及 meta 内的 base/graph。上述三个文件在本地 trace 顶层均不存在；本地 `single-query-pageflow-20261207/inputs.json` 和 `results/inputs.json` 是候选元数据副本，必须比较身份后重映射。两份布局 NPZ 和完整图/原始向量未在本轮所查 trace 树找到。13,653,336,064B 后端不能从结果汇总重建。禁止用不同数据前缀替代。pageflow 保存的 inputs.json 明确 base=/dev/shm/hbf_gemm25m_base.f32、取已核实 official25M 的前10M，graph=/home/kec23008/hbf-blockgraph-2026-11-24/graph.u32，graph SHA256=485a596441eaa1f517b64472cc7822076937f4b2a939db8c0c84d43e01f17d22；不能混用较早另一10M文件。
2. **单查询夹具**。`final/run.py` 的 FIX 为 `/dev/shm/single-query-resident-kec-20261207/fixtures`；本地 pageflow `fixtures/` 实际保存 query/ref，可用于路径修复候选，需按文件哈希和 query 身份绑定。resident 的 `prepare.py` 依赖本地已保存 `reference/probe.py`，后者又引用 `/dev/shm/trace-page-layout-latency-v2-20261204/data`、顶层 `followup/queries.npy`、完整 base/graph/layout。`latency-v2/data/frozen.json`、`gt_test8.npy` 以及 batch/CTA `inputs/` 下相应副本在本地存在，由布局工作流负责原件；本工作流不重复收录范围外文件。原脚本可能一导入就检查 GPU、分配内存或创建结果目录，不能把 import 当最小只读检查。
3. **CAGRA stage 源码和证据**。`generate.py` 需要相对 `cuvs-26.02.00/cpp/src/neighbors/detail/cagra/{search_multi_cta_kernel-inl.cuh,device_common.hpp}`。本实验目录只有9个源码/报告文件，无该 checkout、生成后的 search/device 头文件、driver_matched 和测量数据。报告称原始 `pair_summary.json/txt`、`pair_b*.csv/u32`、`diag_b*`、`verify_cache.log`、NCU 在 `/dev/shm/kec23008-cagra-stage/`，当时尚未备份。本次没有确认远端是否仍存在，这是优先抢救项，不得把报告中的数字冒充本次独立审计结果。cuVS 26.02.00、CUDA12.9、`-rdc=true --maxrregcount=64 -DCUDA_API_PER_THREAD_DEFAULT_STREAM` 是报告中的匹配编译要求。
4. **动态 CAGRA 数据**。`hbf-dynamic-cagra-2026-11-19/graph.u32` 本地不存在；10M×200 FP32 base、degree64 图、确认 query/test_gt 应从记录的远端实验目录恢复并校验身份。`hbf-cagra-kernel` 有本地 profile/结果，stage 缺失不能据此补齐或代换。
5. **CUTLASS/选择器链**。`hbf-cutlass-2026-11-19/bench.py` 读取 `hbf-gpu-endtoend-2026-11-19` 的准备/运行逻辑，加载本地 libcutlass*.so；`hbf-epilogue-topk-2026-11-23/build.py` 依赖范围外 `hbf-gemm-issue-2026-11-20/cache.cu`（本地存在，需总集成协调其 owner），以及 CUTLASS v3.9.2、Faiss 源码、RAFT/cuVS/RMM 与 RAPIDS include。Faiss v1.16.0 commit `6ccfd5f9be2283ebc037564bb45c6ba63b71e96a` 和 cuVS/RAFT26.02.00 记录在 official-topk README；本地 official-topk 没有 `faiss-src` checkout。恢复 pinned upstream 与许可证，不把第三方 checkout 混入项目提交。原始 .so 保存外部；不以现编译版本冒充测量版本。
6. **冻结候选数据**。persistent/strong-kernels 依赖 `/home/kec23008/ivf-shared-layout-2026-11-18/{refine_inputs,test candidates}` 和 `hbf-real-rerank-2026-11-19/bf16.npy`；端点/CUTLASS 依赖原 IVF 列表、8GB base、2048内容去重 query/精确 GT。报告明确80MB query/GT/list-ID bundle 和 raw vectors 留远端。BIGANN 依赖 `/dev/shm/kec23008-anns-distance-shapes-20261119/bigann-data` 的真实候选记录与 reference_keys，保存的答案不是候选原始数据的替代。
7. **工具库环境**。CuPy、NumPy、CUDA runtime/compiler、cuBLAS、cuVS/RAFT/RMM、NVTX、Nsight Systems/Compute、Compute Sanitizer 按各实验记录恢复；跨卡报告中 CuPy14.2.0/14.0.1、CUDA runtime12.9 不应被统一成一个虚构环境。A6000 sm86 的 FP8 解码与更新架构不同。机器上的可用库与远端版本本次未验证。

## 入口和最小检查

优先阅读 pageflow `REPORT.md`/`final/PROTOCOL.md` 与 resident `RUNBOOK.md`；恢复数据后才按 RUNBOOK 顺序执行 prepare、edge、sanitizer、full-backing gates、独立普通计时和 profiler。scorepaths 只使用 `final_v3/`；pageflow 只使用 `final/` 作最终比较。CUTLASS 使用 `bench_final.py` 与对应冻结动态脚本；shape-topk 的 `accepted.py` 是 smoke，配对性能入口 `final_run.py`；official-topk 用其 README 的固定工作目录与版本。以上是历史入口指认，不是执行授权或本次重跑结果。

本地可执行只读最小检查（由总集成运行；不会 import 实验代码）：

```sh
python3 anns-hbf-sim/docs/curation/2026-12-08/workstreams/gpu/verify_manifest.py
```

本工作流实际运行过该检查；结果见 `verification.json`。AST通过不证明动态exec字符串、CUDA/C++、数据质量和计时正确性。重新做 GPU 性能实验不属于本轮。

## 总集成必须处理

- 为真实缺失数据建立获取位置、身份/hash和授权；未确认仍可取得的 tmpfs 必须标 pending，不能填写伪下载链接。
- 跨工作流绑定 latency-v2/EventLab/OnlineHbm、IVF/rerank 和 gemm-issue 的源码依赖。不要用共享最新版覆盖各实验冻结副本。
- 保留 manifest 中 external-artifact 的源文件、SHA和建议 artifact_target；本次未复制或发布。日志、二进制、profiler 原件均不进入普通 Git。
- `archive-invalid` 与 `status=superseded-or-invalid-not-default` 的外部原件都不得进入默认结果表；没有收益、样本少或存在更强后续基线本身不等于原始测量无效。
- 检查数据/第三方许可证、报告中远端用户名与机器路径的公开披露策略；本清单记录定位不等于批准公开数据。
