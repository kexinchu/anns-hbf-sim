# E055 交接

[结果和图](README.md) · [各次运行](analysis/runs.csv) · [原始点](analysis/points.csv) · [独立复查](verification/review.md)

执行顺序为查询与阶段标定、SG3 重放、汇总、绘图和独审。核对时以每次运行的 raw/source 和 run.json 路径为准，当前代码包括后续修复。时钟与 CPU 核验均在独立协作锁内运行，GPU 标定采用 build/laion-ivf/scale/data/30m.gpu.lock。设备的默认 NVML 与内核驱动不匹配，GPU 子进程临时使用系统现存 595.99.02 库。未更改驱动或系统配置。

- [cagra-001](results/cagra-001/run.json) 因宿主盘拥塞中断。保留完整前缀。[cagra-002](results/cagra-002/run.json) 换本机另一盘的向量文件重跑，通过编号映射和前缀比对。[cagra-004](results/cagra-004/raw/verified.json) 复核全部向量的 SHA-256 和 32 档页记录。
- [clock-bang-001](results/clock-bang-001/run.json) 未能把临时文件名转换为路径对象。修复后运行 clock-bang-002。另两次 [app-primary-001](results/app-primary-001/run.json) 和 [app-extra-001](results/app-extra-001/run.json) 的预处理价表缺少批维度。显式扩展至 256 个批次后两次 002 重跑成功。失败记录不参与汇总。
- [lists-001](results/lists-001/run.json) 逐页核验，[lists-002](results/lists-002/run.json) 在磁盘拥塞时采用较低读量的独立导出，二者轨迹逐字节一致，实际计时使用后者。[lists-003](results/lists-003/run.json) 已复核补充 5 档 SPANN 全部返回 ID。
- [GPU 首次](results/gpu-001/run.json)与[复测](results/gpu-002/run.json)仅用于 CAGRA 本地阶段计时。统一重放使用 CPU 编码的逻辑页，SQ/CQ 由 GPU 计价模型另收。不会用本机计算耗时替代 H200 整体服务时间。

下一步如需评价可支撑的峰值吞吐，按相同显存和延迟约束对各方法扫描批宽和在途批数，并验证模拟费用对主结论的影响。本轮只完成同批对照，图未写入 paper/。

2026-12-28 追加记录。独立调批见 [E057](../E057_tuned-recall/README.md)。用户指定的 [主图路径](figures/recall-qps.pdf) 现为 E057 主图副本。原 [B4 PDF](figures/recall-qps-b4.pdf) 与 [PNG](figures/recall-qps-b4.png) 与首次出图记录逐字节一致。E055 的原始运行和各数据表未更改。
