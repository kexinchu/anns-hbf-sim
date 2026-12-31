# LAION 两条实时 CUDA 查询在主机驱动 NAND 读重试下的结果

在包含全部 100 万个原始 LAION 向量的 HBF 上，让 q0 目标页的首个物理感测返回读状态 0x6、RUSER 阶段 3。主机在同一 64 B 地址重新发令，设备以阶段 6 再次要求重试。预算为 2 时，阶段 6 取得有效数据，IVF 与图搜索均返回与原生 CUDA、全库真值一致的有序 Top‑10。目标页分别是原始第 393575、293226 页。每种方法各设一组相同负载、无注入的基线。[逐组指标与告警时间](result.json)

| 工作负载 | 关闭故障的模拟媒体等待 µs | 两次重试的模拟媒体等待 µs | 关闭 / 开启的总物理 sense | 提交 CUDA 评分的 4 KiB 页 |
|---|---:|---:|---:|---:|
| IVF，40 probes，256 个候选 | 109.862634 | 111.496384 | 256 / 259 | 256 |
| 图，24 轮 | 866.005812 | 867.683312 | 1,936 / 1,939 | 1,936 |

两个目标页在开启故障时各经历四次物理 sense。第一次取得无效数据后，同一 4 KiB 中的另一条普通 64 B 命令重新填充了缓存。后来的两条重试命令均穿过真实链路，并再次占用 NAND。由设备与主机两侧的状态、扇区地址、重试阶段、发令、接受及响应时间独立核对。其余页可与这些操作并发；增加三次 sense 的次数与查询媒体等待的增量分别衡量不同的量。[原始事件与数据页的独立核对](independent.json)

第五组保留相同 IVF 查询，将预算降为 1。第一轮收到两次 0x6，主机只交接阶段 3 的重新读取。服务在目标页返回一次载荷为空的 `PAGE-ERROR ... ReadRetryBudgetExhausted`，另外 255 个完整页全部返回且逐字节验证。GPU 端点在此次取数失败后终止检索，0 个候选页送入精排，没有生成替代 Top‑10。已提交工作随后正常排空。[失败组逐页记录](ivf-exhausted-pages.json.gz)

**数据和计时。** 每个工况从独立全库映像开始，共 500,000 个 4 KiB 页、1,984 个活跃块。两个主机通道，每通道两个 die、两个核心链路，每 die 十六个 bank、三个备用块，八个前台帧。媒体 tR/tPROG/tBERS 为 2.72/20/100 µs。此组关闭巡检、读扰触发和热节流，所有工况均未触发块迁移。两种算法在 RTX 4060 Laptop 上独立运行真实候选选择与评分；端点的原始 FP32 文件回退已关闭。每轮原生页面集合必须与驻留参考一致，控制器按参考记录的首次出现顺序发令，模拟时钟使用固定的驻留 CUDA 间隔。每个有效返回页校验 SHA256，再把其 FP32 内容交给 GPU。图逐轮校验全部候选和带展开标记的有序 beam。上表为模拟时间；五个全库实例的初始化、查询、销毁和审计共用墙钟约 135 秒。

**规范与界限。** OCP v0.7 表 12 和 §11.5.1.6 给出 0x6 的无效读数据、重试阶段以及同地址从 RUSER 到 ARUSER 的复制要求。表 8 将具体阶段定义留给产品。这里的两次错误、阶段值及重试预算均为定向测试设置。这些读事件没有提供器件 ECC 率、寿命、真实硅片额外延迟或总体请求分布。[OCP 表 8](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=41) · [表 12](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=60) · [§11.5.1.6](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=120)

在仓库根目录复算。固定 Release 的 SHA256 为 `c50de7240927a36bcf491b0b43394e75d56315cb2ec584df026f410eaf35053f`。检查器可以仅凭归档和原始向量、CUDA 参考记录核对设备事件。实时复算会持有公共 GPU 锁；新目录保存本次运行的数据和时序。

```sh
.venv/bin/python calibration/laion-read-retry/check.py
. build/hbf-ftl-audit/laion-cuda-closure/env.sh
.venv/bin/python calibration/laion-read-retry/cuda_verify.py \
  build/hbf-ftl-audit/rolling_page_server-read-fault-pin build/laion-ivf \
  build/hbf-ftl-audit/rerun-laion-read-retry
.venv/bin/python calibration/laion-read-retry/check.py --folder build/hbf-ftl-audit/rerun-laion-read-retry
```

**缓存旁路的负对照。** 在线路层 4 KiB 的 64 个分片场景中，从同一份已经生成的设备实现创建一个临时副本，只撤去两个针对非零 ARUSER 阶段的缓存旁路条件，分别对原库和变异设备重新链接同一份检查程序。原库在普通读和带尾部批提示的两种模式下通过全部十组。变异设备在首组即因缺少真实后续设备/主机状态被检测出。脚本只在临时目录编译副本；仓库 donor、Release 与 GPU 试验均保持原版。运行 `.venv/bin/python calibration/laion-read-retry/check_cache_bypass.py` 可重做此验证。[线路测试](../../tests/hbf_read_retry_wire.cpp) · [变异脚本](check_cache_bypass.py) · [实测结果](cache-bypass-mutation.json)
