# NVMe 时段漂移独立只读审计

2026-11-23。未启动任何新基准、未 sudo、未改设备/内核/CPU 设置、未读取或重新哈希大型图数据。读取已有 run/summary/case/native CSV/time 文件、小型答案文件，以及 sysfs、文件元数据；未提权尝试 SMART 返回权限拒绝。此报告不把设备级计数当成设备内部服务时间。

**结论：存在已复现、足以破坏跨阶段QPS排名的时段漂移；直接证据定位到块层可见的读响应路径，但尚不能把原因细分为SSD内部服务、主机排队/完成处理或设备后台状态。不能称为已证明的GC、热限速或HBF固有残余。**

## 直接证据

相同配置：tune256、512-query warmup、CPU32–39、T8、nav10、memL16、L40、W16、cache0、use_ratio1。早期19:00 UTC；健康交错复测19:14 UTC。

| 方法/版本 | QPS | 全进程窗口完成读请求 | 全窗口读MiB | Δread_ticks / Δreads |
|---|---:|---:|---:|---:|
| Starling 早期旧版 | 3789.54 | 35756 | 139.6797 | 0.2106 ms |
| Starling 晚期旧版两次 | 1455.25–1459.78 | 35756 | 139.6797 | 0.6024–0.6101 ms |
| Starling 晚期修正版两次 | 1483.12–1487.13 | 35756 | 139.6797 | 0.5991–0.6034 ms |
| Octopus 早期旧版 | 3901.41 | 27177 | 106.1602 | 0.1002 ms |
| Octopus 晚期旧版两次 | 1477.03–1600.52 | 27177 | 106.1602 | 0.2410–0.2533 ms |
| Octopus 晚期修正版两次 | 1440.07–1597.40 | 27177 | 106.1602 | 0.2498–0.2605 ms |

- 旧版早/晚 binary SHA256、adapter SHA256 完全相同；线程、CPUmask、查询/预热文件、nav、L/W、cache参数、库目录相同。晚期两个版本同时慢，不能把约2.5倍退化归因于cache-counter补丁。
- 同方法所有这些运行的完整ID文件与距离文件SHA256相同，recall相同。Starling每query平均46.5742读、3.8672非空批次、8878.10距离比较；Octopus35.4570读、10.4805批次、6989.06比较；早/晚数值均相同。不是算法工作量变大或搜索质量要求变高。
- 晚期所有8个健康窗口host写请求与写字节增量均0。相同读量下读请求累计等待增加约2.5–2.9倍，支持I/O响应路径的时段差异。设备级计数窗口包含load、warmup、search，而QPS仅计search；不能拿窗口累计读时直接做search阶段百分比分解。
- `native_io_us`与`native_cpu_us`均为0，且明确标记timers_valid=false；不得把0当作没有I/O等待或CPU消耗。

Linux文档把read_ticks定义为请求在块设备上的累计等待时间；当前iostats文档将其范围描述为请求分配到块层完成。它包含并发请求时间，不能分离驱动提交前等待、设备服务和完成处理，也不是纯NAND时间。`io_ticks`还具有并发计时局限，20%或40%的窗口busy fraction不能用来证明NVMe尚有对应百分比的可用带宽。[Linux I/O statistics](https://docs.kernel.org/admin-guide/iostats.html)、[Block layer statistics](https://docs.kernel.org/block/stat.html)。

## 已核对的实现与主机混杂

**图与loader。** 实际索引是同一路径`sift1m_disk.index`，819204096B；当前inode7604664，ctime为18:50:20 UTC，早于两个阶段，且没有symlink重定向。两边loader均报告C5、200000页、每页5节点、R64、nav10的99733节点。已有独立openat诊断显示metadata普通open与实际graph reader的O_DIRECT open两次打开；不能把metadata open误当成查询走page cache。未在当前测量中重新读取819MB图哈希，因而本次没有重新证明每个字节未变；现有部署哈希、相同文件元数据、loader与答案/工作量一致共同支持图未替换。SSD内部物理映射变动不反映在inode/mtime里。

**温度。** monitor实际记录的是nvme0对应hwmon0 Composite：早期38.85°C，晚期35.85–36.85°C，晚期更低。此次sysfs为36.85°C，alarm0、max76.85°C、crit79.85°C。这不支持“当前可见composite过热”解释；但缺少SMART的热管理次数/累计时间和内部传感器历史，不能排除过去发生过限速或不可见的控制器状态。其他CPU温度39–53°C不能混当这块SSD的温度。

**SMART权限。** `/dev/nvme0` root-only；`nvme smart-log /dev/nvme0 -o json`确切返回Permission denied。smartctl未安装。未sudo、未尝试改权限，因此没有热降速计数、内部写入/GC、健康错误等SMART证据。

**CPU/NUMA/PCIe。** CPU32–39为socket/node1的8个独立物理核；NVMe在node0，local_cpulist0–31。这是共享的跨NUMA访问配置，不能单独解释时间跳变。当前intel_pstate active、governor powersave、EPP balance_performance、turbo开启；当前频率约0.8–2GHz是瞬时快照，不是搜索区间有效频率。缺少两个阶段的频率/APERF-MPERF/内存驻留节点/IRQ历时，CPU频率与完成调度因素没有被排除。部分晚期运行有数万involuntary context switches，但另一些同样慢的旧版运行仅25/35次；所以context-switch风暴不是全部慢运行的必要条件。

当前PCIe链路8GT/s×4，设备声明最大16GT/s×4。没有早期对应值；不能据此宣称链路从Gen4降到Gen3，可能一直受插槽/上游限制。当前scheduler none、nr_requests255、APST默认最大延迟参数100000µs；这些只是现状，既不是历史变更证据，也不证明某一电源状态正在导致延迟。

**空闲观测边界。** root保存的约3秒idle检查中，CPU32–39忙比例0–1.33%，NVMe diskstats各字段完全未动，支持当时没有host请求并发。它不能排除前后测量窗口的其他活动，也看不到SSD内部flash搬移。full4GB部署完成在早期基准与晚期健康复测之间，存在时间相关性；没有部署前后同一anchor的紧邻受控反转实验、内部计数或请求级块层trace，不能证明“4GB写入触发GC”这一因果机制。

## 对比较的约束与最小后续方案

1. **禁止把early3.8k与late1.5k混合排序、拼接Pareto曲线或选择各方法跨时段最高值。** 已有阶段只可用于质量/内存可行性和粗筛；正式速度比较需在同一稳定时间块重跑所有入围配置。
2. 将固定cache0 anchor插在每个短时间块前后；块内交错随机方法顺序、做配对重复。预先设置anchor稳定门槛（例如前后漂移超过10%即不作10%收益判决），保留所有失稳记录；不能删除慢样本而保留快样本。
3. 不按anchor比例把旧QPS机械归一化：不同方法的CPU/I/O/并行敏感度不同，比例校正本身需要验证。若没有稳定块，结论是当前设备/环境无法支持可靠QPS排序，而不是某方案无剩余空间。
4. 在root现70点结束后的正常基准复测中记录频率、线程CPU/上下文切换、请求分阶段时间和时间块边界；若以后获得诊断权限，再补块层insert/issue/complete与SMART热管理/错误计数。此审计没有启动这些额外实验。
5. 现阶段可以说“相同真实ANNS工作量遇到读响应时段漂移”；不能说已分解出设备纯服务时间，更不能将差值映射成HBF sense、bank失衡或GPU依赖残余。

原始审计输入：`drift_run_records.json`（读取时已完成的163个case窗口，后续仍在运行者不包含）、`drift_matched_case_details.json`（10个早晚匹配case的config/native统计/答案hash）、`drift_system_snapshot.json`、`drift_pcie_snapshot.json`。本次只读快照不是持续硬件profile。
