# HBF-ANNS 本地研究资产整理方案

执行更新：本文件保留初始盘点时的方案与状态；随后用户已授权五会话并行盘点和统一发布。实际执行状态见 [INTEGRATION_REPORT.md](INTEGRATION_REPORT.md)。

日期：2026-12-08。状态：初步盘点完成；未迁移、删除、暂存、提交或推送。此次仅新增本目录的盘点文档与脚本。

## 已核实的现状

- `anns-hbf-sim` 是独立仓库，origin 为 `https://github.com/kexinchu/anns-hbf-sim.git`；父目录属于另一仓库 `paper-manager`。后续所有 Git 操作必须显式指定目标仓库。
- 当前本地 HEAD 为 `ea763b7`。未 fetch，未核实远端当前 HEAD、分支保护或可见性。
- 原有4个 tracked 文件未提交：CMakeLists.txt、README.md、scripts/prepare_eventlab.py、src/online_hbm.hpp；另有448个未跟踪文件（不含本次盘点）。不能直接批量 add 或把现有修改归属到本次整理。
- 文件名初筛93个文件/目录，约30,717个文件、27.48 GiB逻辑大小；79个文件>=50 MiB。排除 build/vendor/.git/cache，未跟随符号链接。93项包含待判断的相邻研究，不代表93项全部应迁移；这是当前目录范围的初筛，不是全磁盘穷尽扫描。
- 代码文件初查发现151组跨顶层目录的字节相同副本（仅检查非空、<=1 MiB、指定代码扩展名）。相同副本不意味着可以直接删除：它们可能是不同实验的冻结源码证据。
- 内容检索补充候选：bigann1b-residency、dino1b-deployment，以及3个bc相关目录。只含HBF关键词不等于属于本项目；需审查依赖或对照价值。

## 保留什么

“有用”按可复用代码、可审计证据、复现依赖、解释失败和研究边界判断，不按是否取得正收益判断。

| 处理级别 | 内容 | 处理方式 |
|---|---|---|
| 当前入口 | 可复用模拟器、当前正确的搜索执行器、配置、测试、复现脚本 | 纳入代码与文档；记录当前验收范围 |
| 研究证据 | 正/负结果、实验协议、逐查询汇总、审计、冻结源码与哈希 | 按实验ID保留；区分CPU逻辑、CUDA计时、条件模型、oracle |
| 历史/无效 | 被替代基线、错误计时、未过recall、失败smoke、错误profiler配置 | 保留原因和替代关系；不进入默认结果表；重要失败原始数据仍归档 |
| 外部大工件 | 全量trace、模型/索引、数据快照、压缩包、NCU/NSYS原件 | 本地artifact区或后续发布附件；Git保留定位、大小、SHA256和再生/下载说明 |
| 可再生临时项 | build、缓存、二进制、临时输出、完全重复的传输包 | 默认不纳入普通Git；本轮不删除 |
| 相邻研究 | HNSW通用预取、其他ANN项目、BrowseComp/Agent内容 | 先隔离审查；只有直接依赖或必要控制才纳入 |

## 主题与具体来源

| 主题 | 优先保留来源 | 重点判断 | 拟归入 |
|---|---|---|---|
| 模拟器、协议与校准 | 仓库现有src/tests/calibration/gpu/docs；anns-simulator-audit-2026-11-22；HBF-ANNS-Simulator_ARCH.md | 保留CAGRA/page lifecycle、统一时钟、block-PQ device和resident C5失败校准边界；不合并成“全部已联合验收” | 保持原目录，补docs索引 |
| 页布局与候选扩展 | trace-page-layout-10m-2026-12-03 下 static-rule-v1、trace-analysis、layout_swap、recall_gate、cap_ablation、budget_optimizer；hbf-blockgraph-* | 保留R0-16负结果和正负因果案例；分开插值95%点与实际参数结果 | experiments/layout/原实验目录 |
| GPU执行与评分 | trace-page-layout-10m-2026-12-03 下 single-query-*；hbf-distance-*、hbf-cagra-*、hbf-cutlass-*、anns-distance-shapes-*、hbf-gpu-strong-kernels-* | 当前pageflow与resident入口；FFMA/Tensor/half2对照、缓存状态、profiler与普通计时不可互换 | experiments/gpu-execution/原实验目录 |
| 图关联页预取 | hbf-related-pages-a6000-2026-12-03 | v9/v10/v11建立执行基线；v14–18非阻塞/合批/融合；v19–20关键等待与压力调度；v21 trace与因果分析；v22预测；v23和tree-bound回放；必须保留负结果 | experiments/prefetch/原实验目录 |
| 缓存、驻留与算法基线 | hbf-nav-budget2g-2026-12-03、hbf-nav-residency-2026-12-03、hbf-gemm-25m-2026-11-23、hbf-compute-read-crossover-*、hbf-decode-gemm-*、hbf-abc-experiment-design-*、hbf-native-*、hbf-cuvs-* | 32M缓存容量排名变化、官方IVF质量合格控制；25M数据身份；CPU/PCIe不可称HBF实测 | experiments/baselines/原实验目录 |
| 设计与历史 | HBF - ANNS.md/.en.md、reviewed-pilot、design-review、eight-routes、minimal/region计划及早期gate/falsification | 设计假说与验证结论分开；重复文稿不覆盖现有主文档 | docs/research/ 与 docs/history/ |

三个相似名称 `hbf-related-pages-a6000-2023`、`...2026-12-03`、`...2026-12-04` 不能按名字认定重复或错字。需先比较协议、哈希和依赖，再决定保留/映射。

## 建议目录

```text
anns-hbf-sim/
  src/ tests/ gpu/ scripts/ calibration/    # 保持既有结构
  docs/
    research/                             # 当前设计与证据地图
    history/                              # 被替代结论与修正原因
    curation/2026-12-08/                   # 本次盘点
  experiments/
    layout/<original-experiment-id>/
    gpu-execution/<original-experiment-id>/
    prefetch/<original-experiment-id>/
    baselines/<original-experiment-id>/
  artifacts/                              # 拟本地保存大型证据，不直接进普通Git
  manifests/                              # 工件位置/大小/hash/来源/再生方式
```

不要把各实验的backend.cu、run.py、config直接扁平合并。先按原实验ID保留冻结版本和相对结构；共享代码抽取应在复现成功后单独进行。已有第三方source/LICENSE应保留上游归属，不随项目Apache许可直接重新授权。

## 复现缺口：不是搬文件即可

已实际检查到：预取v23与tree-bound的build.sh引用 `/tmp/anns-cagra-closure-20261202`、`/dev/shm/hbf-batch8-v11-20261204/hbf_device.o` 和 libbackend。pageflow运行脚本引用 `/dev/shm/single-query-resident-kec-20261207/fixtures`。

需为每个保留入口补齐：源码版本、依赖pin、数据身份与生成命令、配置、启动命令、质量门槛、计时边界、原始结果定位、审计结果。远程临时路径不能是唯一复现入口；需要定位已有持久副本或取回缺少的源码/元数据，不能用当前版本静默替代测量版本。

现有.gitignore有全局 `*.log` 和 `results/` 规则，会隐藏有价值证据。后续只对明确的精选文件调整规则，不能简单取消所有忽略或强制加入全部日志。

## 可分开的六个会话

本轮只是设计分工，未创建新会话、未委派执行。每个会话输出manifest，先不移动原文件，不提交共享文件。

1. **模拟器与验收整理**：负责原仓库已有修改/未跟踪文件、协议、校准、CAGRA/PQ路径；列出已验收/失败/未知，检查依赖和许可证。独占审查src/tests/calibration及现有核心文档。
2. **预取与trace整理**：负责三个related-pages目录及所有v1–v23、tree-bound；建立实验演进与替代关系；确认基线、预测与完整回放使用相同代码版本和预算。
3. **页布局整理**：负责trace-page-layout中的布局、静态规则、候选扩展及CPU因果分析；不处理single-query-*，避免与会话4冲突。
4. **GPU执行与profile整理**：负责single-query-*及早期GPU kernel研究；挑当前复现入口，保存真实计时与profiler证据，注明GDDR6/HBF模型边界。
5. **缓存、IVF与基线整理**：负责32M/25M、驻留、GEMM、解码、ABC比较；判断相邻HNSW/BIGANN资料是否必要，补强基线与数据来源。
6. **总集成与Git发布**：在1–5交付后统一复制、修路径、README和artifact索引，做去重与复现检查，逐主题提交并推送。其他会话不并发修改README/CMake/.gitignore，不并发git add/commit。

各会话统一交付：`source,target,action,reason,evidence_type,status,superseded_by,dependencies,bytes,sha256,owner`。action枚举：keep-code / keep-evidence / archive-invalid / external-artifact / exclude-generated / review-required。对目录初筛的保留建议必须进一步落到文件级，不凭目录名字删文件。

## Git发布顺序

1. 冻结来源清单与现有Git状态，明确既有修改归属。
2. 采用复制与校验，暂不删除源；每组保留原实验ID。
3. 先提交模拟器当前未归档但已验证的独立改动，再按预取/布局/GPU/基线分批提交，避免一个混合巨型commit。
4. 对数据与大工件生成sha256和可获取地址；未决定发布介质的工件标记pending，不留下伪下载地址，也不声称clone即可完全复现。
5. 对选定入口验证导入/配置/路径、小型正确性测试和必要已有项目检查；纯归档不需要重跑所有GPU实验。声明哪些实际重跑、哪些仅核对旧证据。
6. 明确stage文件列表，检查diff、链接、数据授权、凭据与大文件，再push到上述独立远端；不在父paper-manager里误提交。

本轮未请求额外批准；用户当前要求“先梳理”，故停在清单与方案，没有开始迁移和发布。
