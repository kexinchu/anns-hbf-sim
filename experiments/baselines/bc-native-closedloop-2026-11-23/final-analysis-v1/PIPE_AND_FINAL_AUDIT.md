# 最终统计与 Pipe 路径独立审计

已实际审计冻结结果，未新增 search：180个 timing case全部有效，34个独立配置的36个含辅助要求 cell全部满足各自recall/RSS门槛；5个block的anchor post/pre分别0.9912、1.0060、1.0148、0.9786、1.0514，均未触发15%标记。保留全部block，无归一化或删样本。`final-comparison.json`包含96个双向跨方法配对比较、全部观测值和bootstrap区间。只有5个block，不能把区间解释成设备稳定性的证明；跨方法多重比较未做familywise校正。

4组静态全页cache开关消融的1024×10完整IDs/distances在每个block逐byte一致，继承parent质量/内存要求全部通过。缓存开启/关闭的median QPS倍率为1.445、1.700、1.184、1.716，对应95%区间[1.435,1.485]、[1.650,1.762]、[1.159,1.243]、[1.531,1.755]。这是已兼容的普通缓存收益，不是新机制空间。

## Pipe：512 MiB、8线程两个目标

以下timing字节来自每条timing run自己的native_ios×4096；不是counter/profile代填。每个目标5次×1024查询。所有8个选中Pipe配置均为mode2，beam在冻结候选中竞争但未选中。

| 冻结目标 | 0.95 | 0.99 |
|---|---:|---:|
| 配置 | RaBitQ8/nav50/L20/W8 | RaBitQ8/nav10/L60/W8 |
| timing median QPS | 7201.85 | 2758.09 |
| 5次实际recall范围 | 0.95850–0.95918 | 0.99521–0.99531 |
| peak RSS上界MiB | 433.56 | 290.45 |
| timing平均bytes/query的5次中位数 | 91,008（88.875KiB） | 251,696（245.797KiB） |
| timing bytes/query的5次范围 | 90,952–91,084 | 251,672–251,728 |
| profile：每query最大已发出节点父链深度，中位数/最大值 | 3 / 5 | 4 / 8 |
| profile：按native call时间加权的host-observed inflight | 4.115 | 5.823 |
| profile：最大host-observed inflight | 8 | 8 |
| profile：issued但未expand字节占比 | 5.493%（39请求） | 0.663%（13请求） |
| profile：query内部重复页字节占比 | 0% | 0.051%（1页） |
| profile：issue→host-observed completion p50/p95 μs | 188 / 368.55 | 264 / 494 |

每个profile为32query完整事件，实际CQE长度guard、逐请求/字节/parent/完成/展开/面积对账全部通过。深度是first-discovery-parent链，不是完整依赖DAG或全局rounds。inflight统计到主机FIFO观测完成，延迟包含提交、排队、设备、主机消费，无法分离纯设备服务。未展开预取不自动等于可避免开销；这里的比例不能直接作为等recall下吞吐收益上界。无NAND sense、HBF bank或GPU测量。

0.95目标下Pipe/Starling吞吐比1.538，paired bootstrap95%区间[1.492,1.684]；0.99目标为1.037、[0.978,1.069]，因此高recall下不能声明Pipe相对最接近Starling有10%优势。它们是已有方法之间的差距，绝不称为new-mechanism headroom。

## 插桩差异与开销边界

40个Pipe timing run全部通过独立bytes提取，8个counter run只报告本臂字节。8个profile共256query通过完整事件验证。保存40,960组counter↔timing逐query比对，以及1,280组profile↔timing同query比对；profile查询payload已确认恰为test前32条，并核对冻结SHA256。

512MiB/T8/0.95：counter与各timing block有5–10/1024条结果IDs变化，237–266/1024条读取量变化；counter recall0.95869仍达标。counter QPS7209.34，相对timing中位数1.0010。0.99：0–1/1024条结果变化、39–48/1024条读取量变化；counter recall0.99521，QPS2763.79，相对timing中位数1.0021。不能把接近或稍高的counter QPS解释为“插桩无开销”：这是之后单次counter运行，与不同时间的5次timing比较，控制流与设备状态均可能变化。

完整profile对同32条timing query，0.95每block有0–3条输出变化、6–11条读取量变化；profile/timing同query平均wrapper时延比0.969–1.268。0.99输出全相同、0–2条读取量变化；时延比0.960–0.998。profile仅32查询而timing批为1024，且运行时段不同，因此这些是观测差异而非隔离出来的trace开销。尤其不能直接比较profile batch QPS与1024-query timing吞吐。

## 证据文件

- `final-comparison.json`：最终资格、anchor、96比较、4缓存消融；远端同名文件在`analysis-final-v1/`。
- `pipe-final-summary.json` / `.csv`：8个Pipe配置统一摘要。
- `pipeann/timing-counter-per-query.jsonl`：40次timing与8次counter逐query字节。
- `pipeann/profile-per-query.jsonl`：256条profile逐query完整指标；各profile子目录另有每个request的offset/时间/parent。
- `pipeann/counter-timing-output-differences.jsonl`、`profile-timing-output-differences.jsonl`：逐query差异，未以均值掩盖变化。
- `pipeann/profile-timing-comparison.json`：同query映射核查与观测延迟比较。

原始测试和分析脚本均保留；当前结论限定公开SIFT1M、所测CPU/NVMe与冻结资源/质量约束。
