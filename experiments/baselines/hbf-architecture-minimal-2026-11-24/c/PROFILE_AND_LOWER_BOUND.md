# 独立 Nsight 区间复核与 full-drain 字节下界

以下只读取已有SQLite与时间线，没有运行GPU。复现脚本是
[analyze_gpu_intervals.py](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/hbf-architecture-minimal-2026-11-24/c/analyze_gpu_intervals.py)，结果为
[isolated_profile_union_and_byte_bound.json](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/hbf-architecture-minimal-2026-11-24/c/isolated_profile_union_and_byte_bound.json)。输入文件和monitor都有SHA256。

## 实际 GPU 活动区间

脚本分别定位`ANN_TIMED`和`C_QUERY_WINDOW`，按NVTX对应进程过滤CUPTI记录，裁剪至该区间，并对跨stream重叠区间取并集。以下没有使用CUDA event跨度替代kernel执行记录。

| 128-query诊断 | CAGRA＋精化 | C-direct raw scan |
|---|---:|---:|
| NVTX窗口 |19.075 ms|1,150.751 ms|
| kernel区间并集 |5.161 ms|268.719 ms|
| memcpy区间并集 |2.140 ms|520.201 ms|
| kernel与memcpy交集 |0.01498 ms|48.808 ms|
| kernel/copy/memset总并集 |7.286 ms|740.646 ms|
| 总活动覆盖窗口比例 |38.20%|64.36%|
| 该进程未记录上述GPU活动的时间 |11.789 ms|410.105 ms|

这些是目标进程的GPU活动时间覆盖，不是SM占用率，也不是全部4096-query的利用率。最后一行不能直接叫CPU瓶颈：它可能包括供给等待、主机发射、同步、profiler开销等。不能据此计算生产环境的可实现加速倍数。

C-direct中，300次SGEMM的kernel持续时间合计75.065ms；向量逐元素平方59.765ms，行归约30.765ms，`score_select`49.745ms，`cupy_take`27.792ms。因而不能把268.719ms全部称为distance GEMM；norm、选择与gather同样可见，尚未证明这些实现开销不可继续优化。这里按名字求和只用于分类，整体busy仍使用区间并集。

## 整卡占用和采样隔离

第一次`profile_cagra/raw_scan.sqlite`必须保留为**不能支持独占性能结论的工件**：启动整卡已占约11.3GB，ready时整卡占用减本算法RMM分别还剩8.740GB和11.315GB。`initial_context`这个字段名不意味着那全是本进程CUDA context。旧区间提取保留在`profile_union_and_byte_bound.json`，带INVALID限制。

新的`isolated_profile_*`两进程启动整卡used均为423,428,096B。ready时整卡占用减本算法RMM分别为431,787,008B和445,600,256B，符合正常context/未纳入RMM的小额分配基线。

`isolated_gpu_samples.jsonl`按物理UUID确认二者使用`GPU-474505f8-4b3d-0ba7-65de-8014425baee0`。目标PID1803009和1803552各自存活跨度内，34和29个采样均未见其他同卡compute PID。最大采样间隙分别0.749和1.008秒，因此只能说**观测点无竞争PID**，不能排除间隙内的短暂任务。CUPTI中的deviceId0属于可见设备编号，不能误读为物理GPU0。

## 固定full-drain策略的交付字节下界

对每个实际128-query窗口，设其完整page union有`U`个唯一页。给一个极其乐观的oracle：允许全部8GiB专门缓存raw页，忽略index、workspace和staging，且任意需要的页可预先命中，则仍至少要交付：

```text
LB(window) = max(0, U - floor(8GiB/4096)) * 4096
           = max(0, U - 2,097,152) * 4096
```

正式32个窗口的`U`为4,864,942至4,940,097页。每遍4096条查询：

* 下界：367,297,126,400B，即平均89.672MB/query；
* 实测：392,016,912,384B，即平均95.707MB/query；
* 即使该乐观oracle也最多再减少实测交付字节的**6.306%**。三遍完全相同。

这只是**固定raw full-drain策略下的GPU交付字节下界**。它不是NAND sense次数下界，不是HBF服务时间，也不是端到端速度上界。Bank buffer可能避免sense却仍需要向GPU交付数据。改变ANN算法、表示、候选筛选或近设备计算会改变策略，不能套用该下界排除这些设计。
