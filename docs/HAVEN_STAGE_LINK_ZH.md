# 重排阶段链路 packed-v1：功能模型，不是 HAVEN 复现

旧主路径将每个任务的输入与结果返回各计固定 1000 ps。该假设无法表达输入维度、候选数与返回结果数导致的链路服务量变化。旧默认行为保留；新模型显式选择：

```
HAVEN_STAGE_LINK_MODEL=packed-v1 HAVEN_STAGE_LINK_GBPS=47 HAVEN_DIAGNOSTICS=1 haven_online_probe 2 4 mac32-stream-frames2-v1 u8-100
```

47 GB/s 是测试值，不是论文或 OCP 参数。两个环境变量必须同时提供，带宽为十进制 GB/s、正整数且至多 1000000。仅支持有向量 payload 的路径。

逻辑编码采用每个查询坐标 f64（与当前查询内存语义一致）、候选 ID u32；返回每个结果 f64 score + u32 ID。输入字节数为 `8*dim+4*candidates`，输出字节数为 `12*returned_topk`。无隐式结构体 padding、额外 header 或协议效率系数。传输时间按字节数/带宽向上取整到 ps。每个任务输入独立发送查询，即使多任务共用查询也不省略。该编码是本模拟器的明确假设，未实现实际报文序列化。

输入与输出共享一个非抢占半双工服务资源，按现有 reserve 调用顺序排队；计费完成后才允许提交页面读取或释放结果。该资源不与 EventLab 的页面命令 UCIe 资源合并。二者是两个模型边界，不能由此推出真实物理链路独立或重复收费合理；要做论文对齐，仍需确认物理连接、方向并发、报文编码及边界。此改动未改变 EventLab service-v2/payload-v3。

独立 Python 账本用 bits、SI 秒和 Fraction 推导时间，并重建共享资源预留；三种布局、batch/有限双 frame 路径、三种带宽共 18 个端到端案例对比旧模型 top-k。负例检查 1 ps 错时、单位/编码不符、非法配置；高带宽时向上取整可能掩盖小字节差异，因此不虚报该负例可检出。媒体 ready 时刻仍来自轨迹，账本不证明 NAND/HBM 物理正确性。

诊断输出记录版本、显式带宽、共享半双工模式，旧 `stage_link_ps` 在新版本为 null。所有 calibration/performance 门禁保持 false；没有拟合参数或进行设计性能实验。

## 与完整生命周期参考机联验

`haven_frames_reference.audit` 现在接受冻结的显式 `stage_link_model` / `stage_link_gbps` 参数。默认仍为旧固定延迟；新模型参数不能从输出轨迹反推，也不共享生产实现的计费函数。完整参考同时检查任务准入、共享链路与 MAC/排序预留、有限 frame、页面提交、消费完成和结果释放。

`tests/haven_stage_pipeline_contract.py` 重审上述九个 bounded-streaming 归档（不是新的独立硬件数据或拟合留出集）。每个场景的 frame 回收、vector_compute、media_done 时间损坏，以及未预留候选的计算，都能通过链路局部账本但被完整参考拒绝；另检查错误旧 profile 与非法显式配置。媒体完成时刻仍以观察值作为输入，不代表预测了 NAND 或真实设备时序。证据在 `calibration/haven-stage-pipeline-v1/`。

## 真实 CPU FAISS 最小闭环

`haven_faiss_closure.py` 现用同一原生 IVF-PQ 索引、独立查询与真实数据库字节，在 nprobe=1/4、显式 1/47 GB/s 下执行四组 packed-v1 bounded 路径。完整参考机按查询对应的独立标量整数距离检查结果和生命周期。另增加四个错误查询参考及一次实际 wrong-page 注入，均拒绝；训练、索引和候选字节与原闭环一致，旧模式八份 stdout/stderr 逐字节不变。证据 `calibration/haven-faiss-packed-v1/`，现有 FAISS CI 自动运行扩展后的测试。

这是使用真实库的合成数据功能闭环，未运行 GPU；原 Recall@10 的低值没有隐藏或优化。没有将测试带宽视为 HAVEN 参数，也没有用这些轨迹做拟合/论文验证。
