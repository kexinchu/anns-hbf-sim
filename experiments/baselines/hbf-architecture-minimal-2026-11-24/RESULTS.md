# GPU + 外部容量层 ANNS：三组最小判别实验

状态：A/B/C 主体闭环测量及最终 CAGRA 隔离复测完成；独立工件审核见文末。本文不会把主机 DRAM/PCIe 测量称为 HBF 实测。

## 共同条件

LAION10M，10,004,480×512 FP32，原始平方 L2；tune q0:512，evaluation q512:4608。每次最多128条ready query，当前窗口完成才接收下一窗口。recall@10共同下限0.96，实际recall单列，**不是完全相同recall**。算法显存上限8GiB（index、cache、workspace、staging、pool reserved均计），pinned staging≤1GiB，最多8个活跃计算/供给CPU workers。离线构建资源另计。实际卡是RTX A6000/GDDR6，不能称HBM实测。完整原始向量在主机内存作可读外层，正式测量统一prefault，初始化不计稳态服务。host backing按实际布局单列、不假装相同占用；例如B coupled节点页索引约40.978GB，其他raw dense backing约20.489GB。这里同预算指已冻结的GPU/pinned/worker上限，未声称不同布局具有相同主机RSS或存储占用。

质量、缓存参数用tune选择；C的kernel性能pilot曾用q512:640，所以不称整个evaluation集从未观察。剔除此128条后，C的recall及吞吐结论不变（见独立审核）。本实验也不构成新的独立工作负载。所有性能为B128窗口吞吐，1/QPS不是单query尾延迟。

## A：码精度、GPU计算与外层读取

同一4096粗分区、所有10,004,480个标签完全一致，原生cuVS IVF-PQ不同码长，独立选择满足共同质量下限的candidate/refine参数。补齐流式距离计算、专用fused refinement、完整4KiB读、真实GPU缓存、6worker gather与有界异步供给；没有用慢的通用refine当唯一基线。

| 实测配置 | recall@10 | QPS（约） | 外层实际传输/4096 queries |
|---|---:|---:|---:|
| PQ128，R2048，流式精化 | .97222 | 829 | 15.800GB |
| PQ256，R64，流式精化 | .97871 | 525 | .774GB |
| PQ256，R32补充控制 | .97285 | 506 | 见A工件 |
| 作者原生8bit IVF-RaBitQ，无raw精化 | .96768 | 2596–2598 | 0 |
| 作者原生9bit IVF-RaBitQ，无raw精化 | .97444 | 2793–2807 | 0 |

因此更多GPU码精度节省读取，不自动使系统更快。R32已经达到质量下限却没有比R64更快，不能仅凭候选更少预测吞吐。

真正执行人工1GB/s串行可见性服务后，同一PQ128约205QPS，PQ256/R64约478QPS，R32约482QPS；无限制供给分别约804–819、525、506QPS。选择出现实际反转。该干预保留真实H2D、有限槽和GPU消费，只延迟数据何时可消费；它既不是HBF模型校准，也不是物理1GB/s链路测试。gate不同修订的精确时长/实际grant审计单列于A报告。

原生RaBitQ使“必须向外层读原始向量”在这个容量点不成立，但其自身GPU计算成本仍可能高于压缩图加少量精化。不能只在两个PQ配置之间宣布全局最佳组织。

## 跨组织强基线：原生压缩 CAGRA

使用原生cuVS VPQ256完整R64图构建/search，多CTA、itopk512、search width4、R64终局专用fused精化，完整4KiB供给与训练缓存。不把native压缩图能力改名为新设计。

| 配置 | 实际recall@10 | 三次loop QPS | 外层bytes/query（约） | allocator peak |
|---|---:|---:|---:|---:|
| CAGRA R64+trained cache | .96516–.96528 | 11709 /11913 /11888 | 217KB | 8.478GB |
| 同配置无GPU raw cache | .96516–.96531 | 11327 /11335 /11410 | 261KB | 5.410GB |
| 同配置，人工500MB/s可见性服务 | .96504–.96536 | 1807 /1801 /1805 | 217KB | 8.478GB |
| R128较高质量控制 | .97429–.97437 | 6233 /8558 /8538 | 431KB | 8.495GB |

数据来自`shared/isolated_*`；全部真实返回结果、候选、时间线、配置已保留。原`verified_*`发现进程初始化整卡已有8–21GB异常占用，作疑受干扰诊断工件保留，不能拿来算稳定QPS或cache收益。新测量188次GPU PID采样，在GPU1未观察到外部进程，进程初始化设备用量约394MB；qualityR128时GPU0短暂出现另一个进程，共享host干扰未排除，因此其计时只作完整范围呈现的辅助质量控制，不冒充全机独占。

cache在正式主比较中降低约16.9%外层字节，median loop QPS提高约4.9%，远小于旧异常run表象。所有主case timed major faults=0。

供给充足时CAGRA约11.9k QPS明显优于resident-only 9bit RaBitQ约2.8k；人工500MB/s服务时CAGRA约1.8k，resident-only路径无raw请求不受这个gate影响。这是在共同recall下限下的**实际成本干预反转**，不是“HBF会在500MB/s转折”的物理预测。RaBitQ的两次pass只有最后一遍返回ID存档并独立审核，计时与答案存档口径必须分开。9bit199次NVML采样仅观察到本驱动的GPU1子进程。

## B：图导航、精确数据与反馈依赖

原生GustANN的PQ导航状态和完整R64邻接在本点能驻显存；raw精确距离只影响最终返回集合，不决定下一节点。先做全expanded序列等价控制（完整路径为作者自审，独立审核已核返回值与源码但未重比全部路径二进制），再比较允许同recall下限的candidate cap与packed页优化。

| R64配置 | recall@10 | QPS | 实际4KiB页/query |
|---|---:|---:|---:|
| coupled L768，4 contexts×32 | .96931 | 867 | 612.35 |
| coupled L512，4 contexts×32，最后补齐的合法基线 | .96079 | 1437 | 410.47 |
| resident导航+PQ top64终局精化，1×128 | .96677 | 1151 | 50.78 |

L768两个已测配置间读取降12.06倍、吞吐升约1.33倍，但补齐原生coupled L512后，后者在共同mean recall≥.96下达到1437QPS，反而快于1151QPS的resident L768配置。**因此撤销“拆分胜最强已测原生路径”的速度结论。** L512质量较低但符合预先约定的样本mean下限；其query级单侧95%近似下界为.95841，不能声称总体recall已获得≥.96的置信保证，也不能临时改用CI门槛把它排除。相对于L512，resident L768少读约8.1倍，却没有吞吐优势。这里同时包含驻留邻接、终局候选cap、packed layout、coalescing、缓存容量重分配，不能归功于一个新机制；CPU编排仍可能限制执行，不能把剩余时间叫不可消除GPU瓶颈。4×32异步版约1105QPS，未优于1×128。

独立图边实验从相同R64候选边集合产生geometry32与locality32，节点度数及总边数相同。locality32将同分区边比例42.71%提高到47.61%；但最后有限调参L1536/R128的tune recall仅.94258/.95039，均不合格。**停止这两种subset比较，不汇报无效性能胜负。** 此结果不否定重新构建的R32图，更不等于完成或推翻完整macro/block图组织。

## C：筛选后物化与整块到达消费

窄控制保持相同native PQ筛选及精化，128query×3：candidate页读取约520QPS、24.23MB/128；强制完整route-page drain约120QPS、14.973GB/128。有序结果相同，recall .97422。它只否定本次强制drain，不能否定可取消预取或块到达后逐步筛选。

另外实现真正的arrival-driven raw-FP32 block scan：原生GPU路由、实际row-major完整页、三槽供给、训练缓存、到达后SGEMM+mask+分层top10。对比原生filtered brute force并优化host gather/流水线，最终4096query×3得到recall .97139，115.81–116.92QPS，传输392.017GB/遍，算法peak8.446GB。实际dense配对/合法route配对为3.53倍；这是额外配对，不能叫padding。

它仍未实现所有“外层压缩块+到达后筛选”算法，因此只能排除当前raw dense scan作为有竞争力候选，不能淘汰整个partition组织。

## 真实GPU执行时间线：没有证明GPU已饱和

新增隔离profile各128query，CUPTI按时间区间取并集，未将CUDA event envelope当GPU执行：

| profile窗口 | wall | kernel区间并集 | memcpy区间并集 | kernel/copy重叠 | 全部本进程device activity并集 |
|---|---:|---:|---:|---:|---:|
| CAGRA R64 | 19.075ms | 5.161ms | 2.140ms | .015ms | 7.286ms（38.20%） |
| C raw scan | 1150.751ms | 268.719ms | 520.201ms | 48.808ms | 740.646ms（64.36%） |

这是带profiler的单窗口诊断，与无profile4096query吞吐分开。activity coverage不是SM利用率、occupancy或整卡忙碌率；未记录本进程活动的间隙也不能全归因于CPU计算，还包括host供给、API提交、同步和依赖。当前证据支持继续审查数据供给/编排，**不支持把剩余时间全部解释为GPU不可消除瓶颈**。两profile初始整卡占用约423MB，同卡PID采样仅观察到目标进程；旧profile有8–11GB未归属占用，保留但不作正式瓶颈证据。工件和可重算脚本见`c/isolated_profile_union_and_byte_bound.json`、`c/analyze_gpu_intervals.py`。

## 固定整块策略的理论余量

对每个128query窗口，真实路由要求读取的不同raw页数为U，页大小P=4096B。即使把全部8GiB显存免费用于最理想的raw缓存、忽略所有index/workspace成本，该窗口仍须向GPU交付：

`D_min = P × max(0, U − floor(8GiB/P))`。

对4096query逐窗口相加得 **367.297GB**；实际交付392.017GB。也就是说在本次固定raw完整页drain策略、窗口和布局下，任何缓存方案至多再减少约**6.31%字节**。这是一个宽松的oracle下界，不是说普通缓存已经达到全局ANNS oracle，更不是整个系统最多加速6.31%。改变压缩表示、路由、物化边界或设备侧计算都会改变前提。

这个下界对应89.67MB/query。若要求约11.9k QPS，仅GPU端delivery就至少需要约1.07TB/s有效带宽，尚未计GPU计算、页供给与依赖。其用途是给HBF条件模型必要条件，不是宣称HBF能持续提供这个有效带宽或预测其吞吐。页可能来自bank buffer；delivery次数不能当fresh sense次数，没有内部trace也无法推断bank负载分布。

## 证据等级与当前边界

- 真实GPU闭环：候选/路由实际生成→页请求→主机gather/H2D→GPU消费→top10返回；不是将固定trace乘带宽比。
- 人工供给干预：实际执行额外可见性等待，检验成本敏感性；不能映射为HBF QPS。
- 条件下界：只约束固定策略的必要delivery bytes/compute，不等于NAND sense数量，不推断bank idle。
- 当前没有真实HBF设备或bank/sense/buffer trace；模拟器performance gate保持关闭。
- 10M/8GiB约859B/vector，压缩图与完整邻接能驻留；1B/80GiB约86B/vector不具备相同条件。当前结果不能外推为HBF没有研究空间，也不能证明需要新controller。

## 这轮能够决定什么

1. **码精度/筛选强度会随外层供给成本改变。** 已有真实闭环反转，不能简单规定HBF快所以减压缩，或永远优先少读数据。
2. **本容量点的导航信息可以与终局精确数据分开计费，但不保证因此更快。** 现有resident压缩图能避免大量逐扩展raw依赖；native GustANN的最后L512控制推翻了本地split吞吐优势。这不是HBF特有的新机制。两个局部化R32删边方案质量不够，暂停。
3. **固定raw完整块drain不能仅靠缓存减少传输字节来改变量级。** 剩余缓存字节空间有6.31%的宽松上界；要改变量级必须改变表示、routing或物化策略。不能将这个结果推广为所有IVF/block组织都失败。
4. **没有支持新增controller能力的硬件证据。** 当前验证的是GPU与host供给闭环；HBF sense/bank/buffer仍未测。下一步若继续总体架构研究，需要先跨过“完整导航/码能否驻留”的真实容量边界，同时保留压缩图、resident-only和压缩块三类竞争者；不从本点直接选一种组织。

已实际补强的实现覆盖native cuVS IVF-PQ/CAGRA、作者IVF-RaBitQ、native GustANN及其兼容驻留/精化路径、native filtered BF与cuBLAS块scan。它不是所有文献系统的逐个复现，更不声称穷尽所有兼容kernel/索引参数。[HAVEN](https://arxiv.org/html/2603.01175v1)的设备侧计算假设不能免费加入当前只提供外层读取的硬件预算；本文没有把其模型曲线当测量基线。

## 独立审核结果

三条实现路线由不同agents完成，并由独立agent直接复算已保存输出、GT、资源、时间线与profile。最终有条件通过包含A/B/C主体、9bit RaBitQ、CAGRA12遍、736个gate chunks、两份SQLite profile、固定策略字节下界及最后L512的16,384条warm/timed输出。全expanded路径二进制尚未被独立逐条重比；质量/资源工件通过不等于所有兼容算法已穷尽或HBF性能已校准。

## 可复现入口

[协议](PROTOCOL.md)、[CAGRA复现](shared/REPRODUCE.md)、[基线账本](BASELINES.md)、[A完整结果](a/RESULTS.md)、[A原生8bit控制](a/RABITQ_RESULT.md)、[B结果与命令](b/RESULTS.md)、[C结果与命令](c/RESULTS.md)、[独立审核](review/audit.md)。主机源数据/大索引保留在cloudsys02，根目录`/home/kec23008/hbf-architecture-minimal-2026-11-24`；本地保留脚本、配置、质量答案、时间线和摘要，失败与早期弱实现工件未删。
