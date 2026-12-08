# 正式 IVF 强控制结果

这是本轮已达到召回门槛的官方 IVF 配置，不代表 IVF 参数空间的全局最优。全部实验远程 A6000 GPU1，32M 数据、2GiB预算与固定独立测试集。

IP/PQ48、nlist16384、nprobe4096、R32768、内部batch1、B128、C64、精确排序query分组16、48MiB训练原向量页缓存；最终使用原FP32 L2精排。三rep独立recall均0.9714111328125；候选GT覆盖与最终recall一致。

## 实测完整服务与原向量供数

| 配置 | 中位rep服务时间(s/4096query) | 中位rep平均批次(ms/B128) | 每批实际raw H2D(GB) | 每批冷4KiB页数（批内去重均值） | 全3rep实际raw H2D(GB) |
|---|---:|---:|---:|---:|---:|
| official_ivf_ip48 | 246.885749 | 7715.180 | 8.492358 | 3399324.40 | 815.266392 |
| graph1536_code | 18.653555 | 582.924 | 0.267163 | 128682.26 | 25.647657 |
| graph1792_code | 17.377432 | 543.045 | 0.267160 | 128682.27 | 25.647389 |
| graph1792_joint | 17.033261 | 532.289 | 0.267164 | 128684.18 | 25.647780 |

表中GB为十进制。每个rep是4096条query；完整三rep共12288次查询。服务时间包含输入、搜索、候选返回、缓存查找、CPU gather、实际H2D、距离、选择与输出，排除批间审计/工件写入；由其倒数得到的是有效service rate，不是持续整循环吞吐。

R32768相比图搜索R容量1024带来32倍候选上限。实际传输必须使用表中的去重后payload；冷4KiB页数是每批唯一页计数，不是全测试唯一页数。供数采用vector模式，每个被选原向量2KiB，因此不可把冷页数直接乘4KiB声称实际链路字节。图与IVF候选chunk分别256/64，这一预算折衷已冻结并完整计时。

## 阶段测量边界

正式test未启用profile，正式记录只有service_wall_ns及traffic，没有逐阶段CUDA event或供数host时长；不能为246.886s服务时间编造分项。独立128query Nsight可诊断PQ扫描、精排、选择、显式H2D和CPU范围，但当时GPU0外部任务及归档/模型可能并发，不能将其墙钟或比例移植到正式test。CUDA event为stream跨度，不等于kernel active union；GPU范围、copy与CPU范围可以重叠，不能相加构造端到端。

独立并发profile的GPU机制诊断（不是正式test分解）：

```json
{
  "gpu_kernel_active_union_ms": 253.610576,
  "gpu_copy_active_union_ms": 350.588067,
  "gpu_kernel_union_by_phase_ms": {
    "navigation_official_ivf": 235.533837,
    "candidate_D2H": 0.0712,
    "refine_distance": 12.975971,
    "exact_topk": 5.029568
  },
  "gpu_copy_union_by_phase_ms": {
    "unattributed": 0.016352,
    "candidate_D2H": 11.222434,
    "H2D": 339.337409,
    "exact_topk": 0.009888,
    "output_D2H": 0.001984
  },
  "host_phase_range_ms": {
    "navigation_official_ivf": 391.27892,
    "candidate_D2H": 30.041308,
    "cache_lookup": 1264.193705,
    "CPU_gather": 4482.417395,
    "H2D": 73.255642,
    "refine_distance": 34.82036,
    "exact_topk": 36.025457,
    "output_D2H": 0.14463
  }
}
```

## 正确性与预算

独立CPU审计通过全部候选合法/唯一、冻结身份、GT覆盖、最终答案FP64距离顺序与预算检查。测试未逐一重算全部R距离；校准warmup已完成full-R CPU距离/选择核验。

Allocator peak=2078283748B；physical sampled delta=1988100096B；固定pinned staging=33816576B。physical是采样检查，不是所有瞬态驱动分配证明。

4092去重敏感性沿用共同排除集合，不改变主性能样本；详见同目录deduplicated_quality.json。实际CPU-fed结果不是HBF硬件端到端，HBF sense/bank模型须另列。

机器可读工件：final_ivf_result.json；原始正式工件：/dev/shm/hbf-nav-budget2g-kec23008-20261203/shared-ip48-test48-001/。
