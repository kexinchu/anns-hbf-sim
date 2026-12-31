# 八层 HBF 在连续变温下的保持期限

旧版服务把上次采到的 die 温度保持到下一次采样。八个分别位于物理高度 0–7 的单页块中，粗采样时有五个源块的映射在连续模型的保持期限之后才发布，服务的 `RET-LATE` 却报告为零。新版在同时启用 `--thermal-profile` 与 `--retention` 时，默认用各层在下个采样区间的温度上界计龄。随时输入 `RET-CLOCK` 可以检查当前方式；`--retention-thermal sampled` 保留原有的采样保持模型。

## 物理参照与条件

OCP HBF v0.7.0 表 4 允许 Grade 1 达到八层，表 33 给出 85°C 上电保持 24 h，第 11.5 节给出主机刷新的要求。本实验使用 2 个通道、每通道 4 个独立 die，每个通道内的 die 依次对应偶数或奇数高度。每个 die 安装一个独立的 4 KiB 已知字节页和一个主机备用块。逻辑页号为 0、1、32、33、64、65、96、97。每个发布均检查映射代数和返回的全部字节。[OCP 表 4](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=16) · [表 33](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=106) · [第 11.5 节](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118)

HeatWatch 在其 3D NAND 样品上，用 20–70°C、1,000–10,000 次 P/E 的数据拟合出 1.04 eV，95% 置信区间为 1.01–1.08 eV，拟合 R² 为 0.76。此处以 1.04 eV 将温度转换为相对 85°C 的老化速率；在这个温度区间外的换算属于外推。实验给每层设定 1 µJ/K 热容和 10 mW/K 层间热导，底层与 85°C 热沉的热导也为 10 mW/K，顶部绝热。分别测试顶部 20 mW 持续发热与真实 NAND 事件引起的热脉冲。这些热参数用于构造可解析验证的热历程。量产 HBF 的层参数、芯片误码、真实控制器传感器精度及响应延迟均需实物测量。[HeatWatch §4.2](https://users.ece.cmu.edu/~saugatag/papers/18hpca_heatwatch.pdf#page=10)

初始块的参考等效剩余寿命统一为 3 ms，刷新提前量为 0.4 ms。写入源块的最早成功编程时刻定义其年龄起点，发布新映射前源块保持权威。在这个预老化快照中，对新拷贝重新计龄，从而可以在毫秒级观察 24 h 额定时钟临近期满的行为。

## 两个时钟的独立验证

对于均匀八层导热链，取第 k 个模态的角度 θₖ=(2k+1)π/17。高度 j 的正交基为 2 sin((j+1)θₖ)/√17，衰减率为 2G(1−cos θₖ)/C。Python 参照直接叠加顶部稳态功耗阶跃和源自物理 NAND trace 的即时热脉冲，不调用 C++ Jacobi 求解器。它在每个能量不连续点切段，用自适应 Simpson 积分计算 Arrhenius 等效年龄，随后求得提前巡检和硬期限的首次越界时刻。对全八层加热路径，将积分容差从 2×10⁻¹¹ 收紧至 10⁻¹³ 等效 ms，两种阈值事件的差异均在 1 ps 以内。[独立解析模型](oracle.py)

两个传感器采样或热脉冲之间，模态 n 在某层的温度贡献为 sₙ(0)+aₙ(1−exp(−λₙt))。对区间长度 h，该层的保守温度等于起点温度加上所有模态在 h 时的正温升之和。每个模态是单调的，模态叠加后的内部温峰也在这个界内。对非负激活能，Arrhenius 速率随温度单调增加，因而使用该界计龄能覆盖整个区间的老化。每次真实读感测、编程或擦除注入非零热量时，服务先用旧速率结算到事件时刻，随后重算剩余区间的各层上界。下一次时钟推进重新求出最早的刷新资格。传感器和热节流继续使用指定周期上实际采到的温度。保守时钟上的逾期包含确实逾期和保守余量耗尽两种情形。

| 温度采样周期 | 旧采样时钟的最坏巡检时间误差 | 新保守时钟的最坏巡检时间误差 | 按连续时钟实际逾期的提交数，旧 / 新 |
|---:|---:|---:|---:|
| 2 ms | 664.545 µs，偏迟 | 557.677 µs，偏早 | 5 / 0 |
| 500 µs | 138.971 µs，偏迟 | 132.707 µs，偏早 | 2 / 0 |
| 125 µs | 33.768 µs，偏迟 | 31.975 µs，偏早 | 0 / 0 |
| 31.25 µs | 8.213 µs，偏迟 | 8.105 µs，偏早 | 0 / 0 |

2 ms 采样时，最顶层连续硬期限为 1.783383503 ms。旧版在 2.384846880 ms 发布，超出 601.463 µs 墙钟时间，对应 1.405416 ms 的额外 85°C 等效年龄。保守模式在 1.255530630 ms 发布。两版在最终观察窗都完成八次正确迁移。在 1.9 ms 的截点，连续时钟已有两个块达到提前巡检资格；旧采样时钟触发零次，保守时钟触发六次，已有五次发布，排空后共六次。该差异量化了粗采样带来的提前维护成本。

独立脉冲测试固定两个相邻的顶层块，关闭持续功耗。向最顶层发出真实用户读，单次感测、编程和擦除分别注入 12、1.5、0.75 µJ。由实际发令热脉冲重建的连续年龄显示，旧模式两个发布均晚，`RET-LATE` 报零；保守模式两个发布均及时，报告一次最坏 5.482 µs 的参考等效超额。八层持续加热场景还在固定 1.7 ms 发出同一前台 4 KiB 读。31.25 µs 采样时，旧、新模式的服务时间分别为 31.814、15.496 µs；2 ms 采样时均为 3.299 µs。这个单请求结果体现相对迁移时机，未测量 ANN 查询尾延迟分布。[逐层时间与服务账本](result.json)

## 复算

从仓库根目录执行。Python 检验仅使用标准库。去掉 `--legacy` 可以仅检验当前服务。已归档的各采样控制组同时与旧 Release f0146013 比较，巡检、提交、传感器和真实页结果完全一致。

```sh
.venv/bin/cmake -S . -B build/hbf-ftl-audit/retention-transient-build -DCMAKE_BUILD_TYPE=Release
.venv/bin/cmake --build build/hbf-ftl-audit/retention-transient-build --target rolling_page_server -j4
python3 tests/hbf_retention_transient.py \
    build/hbf-ftl-audit/retention-transient-build/rolling_page_server \
    --legacy build/hbf-ftl-audit/rolling_page_server-staging-f0146013 \
    --out calibration/hbf-retention-transient/result.json
```
