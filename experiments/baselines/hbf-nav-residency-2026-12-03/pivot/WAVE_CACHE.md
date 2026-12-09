# 同步外部请求波次：条件化邻接缓存训练

`prepare_wave_cache.py` 只在远程 CPU 执行。未使用校准/测试查询，未启动 GPU。其结果是候选集合，不是 HBF 时延预测或性能结论。

## 正确目标

原生执行以连续 32 条 query 构成一个 context。在固定训练路径上，第 s 步即使 cache hit 仍推进一次原生 GPU/host 控制轮。因而外部依赖波次数为：

`sum_context sum_step>=1 any_query_in_context(node(query,step) not in P union A)`

其中 P 是实测 allocation 对应的完整 record-page cache 前缀，A 是独立的紧凑邻接缓存；两者严格不重叠。缺失已结束 query 的槽不产生请求。目标不是每条 query miss 数的最大值，更不是 GPU wall 或 HBF critical-path latency。

第0步排除的前提是每条 path 明确包含已供应的 native starter。不能将不含 starter 的 request trace 与含 starter 的 expanded trace 直接拼接后统一删除第0步。

## 候选与控制

1. Residual hot：`frequency_tie_onehop.u32` 过滤 P 后取 K；不足 K 时用 onehop 与确定性 ID 填充。真实使用的容量永远是同一个 K。
2. 完成小波次：从固定 P 出发，优先覆盖需要最少额外不同邻接的训练波次，再补频率节点。这只是启发式初值。
3. 迭代：每个训练波次权重为 `1/max(current_missing_occurrences,1)`；对该波次中的全部非 P occurrence 评分（包括已被邻接缓存覆盖者，避免无条件丢弃已完成波次），按分数重排，残余频率/onehop/ID 作 tie-break。
4. 每个完整候选集合均重新计算上述真实 nonempty-wave 目标。始终保留 residual-hot 初值，只有目标下降（或相同波次下总 miss 更少）才接受。饱和初值不声称有收益。
5. Mean-miss negative control 独立计算 step>=1、固定 P、等长 K 邻接下的精确频率最优解。任何 critical 候选不得声称比此解更少平均 miss。源 hot rank 原先含 step0，若入口未被 P 覆盖，其均值目标不必等于严格最优；脚本明确报告差异。

两份输出邻接集合均按原 node ID 排序，隔离 membership 与 GPU cache slot 排序差别。输出只能用于对应 P/M/K，不可拿前缀代表另一个容量。

## 调用

在 allocation probe 给出真实 M/K 后执行，例如：

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 10 /home/kec23008/miniconda3/envs/gpu-anns/bin/python \
  pivot/prepare_wave_cache.py \
  --page-count 342486 --adj-capacity 65536 \
  --out /home/kec23008/hbf-nav-residency-2026-12-03/<new-versioned-output>
```

输入 path/manifest/page-ranking/hot-ranking 都可显式传参。manifest 必须冻结训练 `[0,4096)`、校准 `[4096,4608)`、测试 `[4608,8704)`，并提供 `paths_include_initial_entry=true`、`training_entry_node`、`source_step0_provenance`。脚本校验所有第0步 ID、page ranking hash、hot ranking 与同一训练路径重算的频率/onehop排序一致性。

输出 `page_prefix.u32`、`residual_hot.u32`、`critical_waves.u32`、`manifest.json`。P 文件中的 key 是 node ID；在原始 full-record index 中物理页为 node+1（页0是header），不要与 packed-raw 页编号混淆。

## 已发现并保留的无效准备

首次 `rankings_conditioned_K65536_M342486` 运行后，独立审计发现：source rows0:512 来自 `request_ready_enqueue`，不含已供应 starter；rows512:4096 来自 expanded records，已含 starter2175604。该目录已标记 `INVALID_SOURCE_STEP0.json`，禁止用于 calibration。必须先按明确 source provenance 归一化路径、重建频率/hash，再生成新版本目录。不能因为缓存可能覆盖那些首节点就跳过修正。

远程 `--self-test` 已覆盖：真实波次不同于 max per-query misses、step0排除、固定P、严格disjoint、精确均值负控、baseline保留、训练饱和。self-test 是目标实现正确性检查，不是算法收益证据。
