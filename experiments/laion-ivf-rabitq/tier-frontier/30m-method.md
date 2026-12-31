# LAION 30M 的 GPU + HBF 检索对照

三条路径共用 30,000,000 条 512 维 FP16 数据库向量和 1,024 条留出查询。查询取 `build/laion-ivf/graph-v1/query.npy[:1024]`，原始 FP32 字节的 SHA-256 前 16 位是 `cbd05e552a87abbc`。真值取 `build/laion-ivf/scale/data/30m.gt.npy[256:1280]`。前 256 条真值对应单独的校准集。Recall@10 按返回的全局 ID 与精确平方 L2 前十的交集计算。

## 三条执行路径

- IVF–RaBitQ 先查驻留索引，再取冷长码页，随后对最终 Top-256 的原始向量做精排。扫描深度由 nprobe 控制。保留前一轮同设备的整条固定 Top-256 曲线。[IVF 计时和地址验证](ivf_method.md)
- BANG 使用上游 BANG-Base 的 GPU 搜索核。VRAM 驻留 PQ 码，HBF 每页放三个节点的邻接表与完整向量。30M 使用全局 ACE-CAGRA 图，有一个固定入口，PQ 分别测试 128 与 224 字节。每轮先得到下一跳的 ID，才知道要读哪些页。测量保留独立 GPU 排序与该轮取页之间的重叠。[构图、可达性和计时口径](graph30/README.md)
- SPANN 使用 SPTAG 的 BKT 选头和 ApproximateRNG 闭包分配。训练集从 30M 中分层抽取 1M，得到 111,727 个头。为全部 30M ID 分配列表，原始列表容量上限按上游 FP32 记录 2,048 页折算。HBF 存储 82,527,928 条完整 FP16 向量及其 ID。每个列表的首地址按 4 KiB 对齐。GPU 用 cuVS 在 SPTAG 头图上路由，按最近头距离的 1.8 倍裁剪列表，整批发布所需读页，随后在 GPU 上精确打分并对重复 ID 去重。扫描上限由 lists 控制。[上游 SPTAG 版本](https://github.com/microsoft/SPTAG/tree/6529a77c3875d325d55e6812f57ab5dd6116e49a)

SPANN 截断后有 33,098 个数据库 ID 无驻留头或列表副本。它们继续计入检索真值，在本组 10,240 个真值位置中占 2 个。验证程序根据最终实际写入的列表、每个查询选择的头与返回 ID 核对召回。

## 吞吐和等待

batch=4，一个在途批次，7 GiB 是显存上限。QPS 为完成的查询数除以所有批次的总服务时间。平均服务时间不含外部到达排队或凑批。GPU 和服务端控制耗时来自本机计时。为 GPU 提供真实数据的 NVMe/主机搬运从计时中剥离，按同一批实际请求的页地址重放 HBF 时序。SPANN 采用整批列表就绪后打分的实现。

HBF 使用 16 个通道，每通道 1,250 个等效读单元，4 KiB 页，sense 为 20 µs，全局 QD 为 20,000，每通道有效带宽为 192 GB/s。表中读页数为批内合并后的物理读页总数除以四。依赖轮数按有地址请求的算法步骤计数，同一轮可以发布许多页；一轮可以需要多次物理 sense。暴露等待指服务时间中未被独立工作覆盖的 HBF 时间。95% 表选取实测 Recall@10 至少为 0.95 的最快工作点。

SPANN 的持续服务测量先为一小组批次准备真实页内容，再固定一个列表预算，连续服务组内不同的四查询批次。每个计时批次都重新执行 GPU 路由，按新选出的地址独立支付一次 HBF 等待，等待结束后 GPU 仅能给实际请求列表中的向量打分。准备好的页数据用于在本机 GPU 上运行打分，显存占用计入 7 GiB 预算；模拟器的每批初始缓存为空。各组前有两个预热批次，数据装载和预热不计入持续服务吞吐。另保存逐查询组交错多档、以及单档查询间从本机文件准备向量的敏感性数据。比较这些协议可以观察本机提供页数据的停顿对后续 GPU 路由和主机控制计时的影响。

## 重放

在仓库根目录、已有固定版本依赖和对应索引的环境中执行。

```sh
bench=experiments/laion-ivf-rabitq/tier-frontier
bash "$bench/spann30_run.sh"
source "$bench/graph30/env.sh"
.venv/bin/python "$bench/spann30_staged.py"
.venv/bin/python "$bench/spann30_check.py" staged
.venv/bin/python "$bench/graph30/analyze.py" test
.venv/bin/python "$bench/compare30.py"
```

SPANN 从原始数据构建的顺序为 `spann30_head.py`、`spann30_build.py`、`spann30_gt_membership.py`、`spann30_materialize.py`。图、全工作点和 95% 表保存在 `figure/30m-*`，SPANN 的逐批返回、头、页目录索引和阶段时长保存在 `build/tier30/spann/p*.npz`。
