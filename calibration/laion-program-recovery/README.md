# 真实查询的 program 故障与前缀恢复

在固定 Release 4a9854f2 上，LAION 1M 的 q0 IVF 完成一轮，图搜索完成 24 轮。每条路径使用单独的紧凑物理映像，将该查询排序后的原始 corpus 页一一映射至连续逻辑槽。阶段间的原生 CUDA 间隔、每轮的 corpus 页号、4 KiB 真实向量和全库真值均来自既有归档。CPU 回放用归档向量验证每个返回页，在返回页中的全部原始 FP32 行上重算平方 L2。两条路径及有故障和无故障两种配置最终均得到同一有序 Top‑10。

| 路径 | 原始查询页数 | 逻辑 copy 程序页数 | 物理编程尝试，对照 / 故障 | 坏位置 (ch, die, bank, block) | 发布后全块实读 |
|---|---:|---:|---:|---|---:|
| IVF | 256 | 256 | 256 / 258 | (0, 0, 0, 32) → (0, 0, 0, 33) | 4 页 |
| 图 | 1,936 | 496 | 496 / 498 | (0, 0, 5, 0) → (0, 0, 5, 33) | 31 页 |

表中的 program 计数截至原始查询结束后的 DRAIN。各故障分支均在迁移目的块第 1 页第一次编程时判定不可用。紧凑 source slot 64 分别对应原始 corpus 页 129612 和 16661。两者各产生一次恢复任务和一次 replay pass，两条重放命令在替换块重新编程页 0 和 1，随后继续剩余行。逐行核对首代 MAP 与 MEDIA-MAP，确认映射到指定 bank 的隐藏块。坏块在失败后没有新的 sense/program/erase 尝试。单独追加一个全块读取，逐页核对来源与 SHA，并在 NAND trace 确认从隐藏块真实 sense 所有 4 / 31 页。该读再次触发迁移并完成第二代发布。两个查询期间，各层 sense/program/erase 数与热计数一致，主机池每次 DRAIN 后都有 64 个 live block、12 个 free、零个 in-flight。

冻结 CUDA 与 CPU 媒体回放能检查数据、归属和恢复逻辑。表格不外推原地址性能。设备侧 replay 可能改变相邻请求的调度，并在原始查询已返回后继续工作。result.json 的 query_media_ps 是各 READ 前台等待之和。主机侧热准入只计入提交的全局请求，内部 replay 的 program/erase 另外计入物理热负载。

## 保留年龄与缓存

另外使用两页定向场景，在恒定参考速率下测量定时通知。对照组首个有效页 0 在 2,081,926,615 ps 写成。故障组在目的首地址写成同一页后遇到页 1 失败；replacement 重新写成页 0 的时刻为 4,232,919,649 ps。下一次 RET-DUE 出现在 104,232,919,649 ps，恰好等于新页 0 的时刻加上设定寿命。此次小试聚焦回放后的 retention 重装时机，完整查询则使用有操作热负载的四层参数和 24 h 寿命。

最终 EventLab overlay 在修复时失效对应的坏物理块。逐页比对使用了哈希和真实感测事件。定向的无关通道缓存隔离、可重复的 failure 及终止失败逻辑另见 tests/hbf_program_recovery.py。早期版本完整查询快照保留于 preceding-release.json。

## 复算

在仓库根目录用 Python 3.11 标准库执行。命令固定 server 的 SHA256 并使用本地原始 CUDA q0 字节档案。输入、原始返回页与 trace 归档在 build/hbf-ftl-audit/laion-program-recovery-final。

```bash
python3 calibration/laion-program-recovery/replay.py
python3 calibration/laion-program-recovery/check_age.py
```

[最终查询账本](result.json) · [年龄事件](retention-age.json) · [旧版本查询账本](preceding-release.json)
