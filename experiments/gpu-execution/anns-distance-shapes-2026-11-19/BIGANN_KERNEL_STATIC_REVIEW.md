# BIGANN kernels 静态复核

范围：只读检查 `bigann_kernels.cu` 的D128/u8距离、tie和分层top10；没有编译或执行GPU。通过静态论证不能代替实际原始结果/CPU-reference parity。

- 最大单条L2及dot为128×255²=8,323,200；normx+normq和2dot最大16,646,400，小于2²⁴。只要GEMM点积确为FP32精确整数，make_keys中的norm转float、乘2、相减和转uint不会因该值域丢失整数精度。FP16准确表示u8；使用FP32输出/累加，不得输出FP16。
- `distance<<32 | id`按distance再按id的字典序排序。CUB默认blocked排列与每线程2/4元素写回一致；~0ULL是合法key范围外哨兵。
- 各tile保留top10再递归merge top10足以保留全局top10。每层输入R与输出stride必须同步更新；输出不得与当层输入原地重叠。
- l2warp调用点的i<R在完整warp内一致，fullmask shuffle在正确block大小下合法。

必要调用前提：warp_u8/convert/soa_u8/make_keys用block256，fused/select256用block128，merge1024用block256；R>0，x/q至少4B对齐。R任意尾块需按ceil除法构建grid/输出。candidate ID应唯一或明确约定重复语义。GPU selftest应覆盖非64/128/256/1024整倍数R、相同distance不同ID、全255/全0和随机query，并逐项校验最终ID/距离，不只recall。

未发现该D128/u8域内必须先修改的kernel逻辑错误。K200不继承上述L2中间值<2²⁴的证明；T2I FP32也不继承整数exact声明。

后续DP4A路径：`__dp4a(unsigned,unsigned,0U)`按4个unsigned u8计算整数点积；每lane的norma+normb最大520,200，2dot最大520,200，差为四维L2、数学非负；32-lane累加仍≤8,323,200。因此unsigned中间式不会因本域负值或溢出破坏exact。`warp_dp`及`fuseddp64/128/256`已纳入待执行的 `bigann_edge_correctness.py`。该脚本覆盖18个R（1至20,003、含各tile边界±1），3类query/数据、UINT32_MAX附近ID、分层merge哨兵、FP32 grouped/bucketed和FP16→FP32 bucketed的完整dot/key/top10 CPU对照；必须由主流程显式`--run`，此审核未执行它。

`bigann_bench.py`窄段修复：graph_time起止事件改成graph内部external event节点，避免Python图提交/事件记录间隙；报告仍为GPU graph span，不是kernel活动求和。`--profile`在选定distance+selection前后调用cudaProfilerStart/Stop，layout与所有路径warmup/correctness在范围之外；Nsight启动须使用`--capture-range=cudaProfilerApi`才遵守该范围。主进程端到端阶段event跨度可能含host调度，继续标为envelope。
