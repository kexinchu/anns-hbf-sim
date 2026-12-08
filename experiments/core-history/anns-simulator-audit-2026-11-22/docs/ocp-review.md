> 历史审计快照：后续独立协议差分与有限资源实现见 [本轮进展](protocol-and-resources.md)。本文件的未完成项描述整理前状态；性能资格仍未通过。

# OCP 对照与审稿验收（2026-11-22）

结论：**研究原型的选定行为子集；不满足完整 OCP 符合性声明；性能实验继续关闭。**
规范：[OCP HBF v0.7.0, 03 AUG 2026](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)。以下页码为印刷页码。条目是项目审计编号，不是官方认证用例。上游测试通过只证明其断言，不能替代独立规范解释。

## 规范—实现—证据

| 项目 | 规范定位 | 实现/证据 | 判定与缺口 |
|---|---|---|---|
| 地址/命令单位 | §4.6 pp22–23; §5.3.1 pp56–57 | EventLab global_request_splitter；本项目 ocp_profile_contract 检查64B/4096B | 常量测试通过不代表所有地址轨迹合法；ANNS 4KiB global read须拆成64个64B命令，不能当作已支持read burst |
| 每bank两页缓存 | §5.3.1(7); §5.9.2.1 p70 NCBB | EventLab runtime/bank_cache.cpp；固定2页 | ANNS staging slots是另一个资源。one_slot对照不改变HBF cache数量；没有实现CSR读写 |
| 命令credit | §5.9.2.1 p70; §5.9.2.3 | EventLab configuration/admission；本项目8个合法、7个非法MOCS配置及selected>supported测试 | 验证解码值，未验证寄存器位编码或逐拍credit协议。Host resident budget不是MOCS |
| 读顺序 | §5.3.1(5–8) | EventLab read_path、read ordering测试 | 分channel组序抽象；没有完整AXI ID接口。有序Pending读明确拒绝；不能声称任意AXI请求都支持 |
| Regular/Batch | §5.3.2 p57 | read_dispatch窗口；上游read_scheduling测试 | 文字和示例存在解释空间，需保留上游design_decisions；本fixture wait=0，未验证真实窗口收益 |
| 写完成、组装、覆盖、顺序 | §5.4.1 p58; Table13 | write_path、上游写/恢复测试 | fixture只用成功初始化；不能用它声称写故障路径被独立验证 |
| Pending转发 | §5.4.3 p59 | EventLab已收片转发、缺片错误路径 | 无序子集；未纳入本ANNS端到端场景 |
| 可选能力 | §5.3.3 pp57–58 | scratchpad/read burst未建模 | 未支持可选能力本身不是强制条款违规，但能力必须不宣告支持；需未来真实寄存器适配验证 |
| 链路/控制面 | §5.1、5.2、5.8、5.9、6 | 事务级UCIe序列化/传播 | 缺逐拍AXI、完整flit/credit、CSR/ADMIN、reset；不具备完整协议一致性 |
| 可靠性/热 | §5.5–5.6、9 | 选定错误注入 | ECC/retry/refresh/thermal未全建模；长时负载与功耗结论不成立 |

规范事实与实现选择必须分开：2页缓存及粒度有规范依据；FCFS、固定sense时延、零窗口、串行HBM是本项目选择。Core Channel零时延/无限带宽是未校准的模型简化，不可把它包装成OCP性能规定。

## 审稿人会阻止接收的推论

1. **“500个测试通过，所以模拟器准确。”** 上游自测有共同实现假设；当前独立检查只有CPU top-k、事件因果、计数及单burst解析式。必须增加独立协议参考机、随机合法/非法序列、地址边界与错误响应差分。
2. **“答案相同，所以数据搬运真实。”** HBF内部是symbolic token，实际字节来自外部sidecar；有错址/坏字节负向测试，但尚未穿过真实GPU迁移路径。
3. **“较低延迟就是GPU–HBF优势。”** GPU时长是注入值、HBM被适配器串行化、Core Channel理想化。三者都会改变排队与重叠；偏差不保证同向，不能称保守下界/上界。
4. **“小数据recall可外推1B。”** 当前256向量、2查询、固定IVF，只检验同语义top-k，不是完整库的Recall@10实验。
5. **“其他模拟器给相似时间就是校准。”** HBXim命令时序模型与FlashLab channel-aggregate-v2粒度不同，不能把不同定义直接做相对误差。SlugLab GPU注入也有同步开销。需同请求、同配置、同计时端点后比较。
6. **“OCP标称链路带宽就是应用有效带宽。”** 尚缺Core Channel/Die端口争用、全路径流控和测量；带宽规格不能替代产品校准。

## 恢复性能实验前的验收

- [ ] 独立参考机覆盖ANNS实际使用的64B读、cache命中/替换、同bank sense顺序、credit耗尽/恢复及所有宣告支持的错误状态；逐命令差分，故障注入必须被检出。
- [ ] 增加有限Core Channel、Die共享资源与GPU/HBM在线争用；明确service与queueing，所有资源占用计数守恒；不得推进越过未知外部输入。
- [ ] 真实GPU最小闭环：官方/可信ANNS实现的候选、实际地址、数据迁移及top-k逐查询一致；记录GPU常驻所有状态。
- [ ] 在独立保留集校准HBM、GPU、链路；预先固定误差判据。没有HBF硬件时只能报告参数化模型及敏感性，不能称实测或完整验证。
- [ ] 冻结查询到达、warm/cold、P99、recall及资源预算；校准与评估数据分离。

上述项目未完成前，允许软件正确性与模型敏感性测试，禁止把这些输出写作HBF实测QPS、P99或整机功耗。
