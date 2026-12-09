- 参考：https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf

HBF 试图把 NAND Flash 从传统的 SSD 存储层，提升为一种直接连接 GPU、具备 TB/s 级读取带宽的大容量存储层。它的目标是同时获得：
- 接近 HBM 的高聚合读取带宽。
- Flash 的大容量。
- 相比经由 SSD 加载模型，减少数据搬运路径。
- 支持大模型权重、MoE Experts、多模型 Serving 和部分 KV Cache 的存放。

HBF 基于 NAND Flash叠层，UCIe连接，带宽信息
- 最多16个独立channel；每个channel访问自己的NAND Die；不允许互相访问
![[Pasted image 20261026144158.png]]

![[Pasted image 20261026144931.png]]


HBF哪些机制
- 数据分布：HBF的大带宽依赖于充分并行访问不同 Channel、Die、Bank； **4KB  N * 16** 就是实际读取理论上最大带宽：N是每个channel中的Bank数量。
	![[Pasted image 20261026151912.png]]
	- Plane 每次读Bank上的一整个 4KB page，然后放进这个Bank的一个buffer中 (2 * 4KB per Bank)。同意时刻最多cache 2 个最近使用的完整page
		![[Pasted image 20261026195755.png|86]]

- 读写粒度：写必须4KB，地址4KB对齐； 读可以是 64B 到 4KB，步长 64B，但不能越过4KB页边界。未命中仍然要做一次 Core die sense，页先进缓冲，64 B 只是缓冲之后的主机侧粒度
	![[Pasted image 20261026152350.png]]
	- load 进 Bank 上的cache之后，每次Host 可以按照 64B 的大小去读取
	![[Pasted image 20261026152807.png]]

- HBF 不提供GC
	![[Pasted image 20261026154414.png]]

- 刷新（可靠性）：除了断电之后刷新之外，读干扰也会触发刷新：一个物理块被读了X次之后需要刷新一次；但是这个问题在SSD中也存在 (Read disturb问题），区别在于传统SSD 由 controller 自主控制， HBF现在需要Host来控制

所以 HBF 最喜欢的 workload 是：large + read-heavy + predictable + burst-friendly

##### ~3TB/s 的HBF配置 （按照OCP）
| 参数                 | 配置                                                                              |
| ------------------ | ------------------------------------------------------------------------------- |
| UCIe host channels | **16**                                                                          |
| 每个 channel 的数据宽度   | 64 bit，即 8 Byte                                                                 |
| 每 lane 速率          | 32 GT/s                                                                         |
| 每 channel 原始带宽     | \(32 x 8=256\) GB/s                                                             |
| AXI 链路协议效率假设       | 75%                                                                             |
| 每 channel 有效带宽     | \(256 x 75\%=192\) GB/s                                                         |
| 整块有效带宽             | **\(16 x 192=3072\) GB/s，即 3.072 TB/s**                                         |
| 每个channel 多少Bank   | 4 KB / 256 GB/s = 16ns;<br>HBF sense page的时间选择 20us；<br>需要 20us / 16ns = 1250 个 |
- 核心不是要求所有bank一起完成sense，而是看完成的 pages 是否能够以 16ns 的间隔稳定出现。
- 但是如果数据 集中在一些bank上，就会因读数据导致无法 16ns 供给一个page  （增大batch可以缓解，多请求同时处理能够尽量摊平）


#### Why need HBF for ANNS
- 十亿级（1B+）向量检索正在向 GPU 迁移，但长期卡在存储断层：HBM 装不下（Capacity Wall），DRAM/NVMe SSD 带宽太低（Bandwidth Wall）。HBF 通过 UCIe 直连 GPU，提供 TB 级容量与 ~3 TB/s 带宽，表面上同时消灭了这两堵墙。
- 但是直接把现有 GPU-ANNS 或 SSD-ANNS 搬到 HBF 上，几乎吃不到 3 TB/s 的红利。HBF 既不是“大一点的 HBM”，也不是“快一点的 SSD”——它是一种高聚合带宽、高访问延迟（20 μs）、无全局缓存的新存储形态。

- 原因：高带宽-高延迟制造了2种类型的浪费
	- 根据 Little's Law：$N_{\text{inflight}}=\frac{BW\times L}{P}$; 其中 $BW$ 是目标带宽，$L$ 是读取延迟，$P$ 是每个读取请求的数据量。3 TB/s 和 20 μs 延迟决定：$BW\times L=60\text{ MB}$ 。意味着HBF需要同时维持约 **60 MB** 的并发读才能饱和(~2048个4KB page)，现有 ANNS 算法在 HBF 上会遇到：
		- Temporal Waste：图检索是串行依赖（读一跳 → 算距离 → 决定下一跳），单请求并发度远低于 2048，海量 Bank 空转；强行攒超大 batch（~229）在线上 Serving 会违背延迟约束。同时，细粒度的串行依赖还会把 GPU 切碎成海量低效小 kernel。
		- Spatial Waste（空间/页内浪费）：HBF 没有 SSD 的全局热页缓存（每 Bank 仅 2×4KB），随机小向量读取让每次 20 μs 的 page sense 只拿走 少量的有效数据。
- Obs：资源关系变化
	- 传统的 DiskANN/Starling 还是 GPU-ANNS （CAGRA），所有算法都建立在：I/O 带宽和算力约束上，要“少读、少算、精打细算每一步” 
	- 在 GPU（Ada/Blackwell 级）+ HBM + HBF 架构下，情况改变了： 
		- HBF 的容量（TB 级）、并发带宽（3 TB/s）以及新一代 GPU 的并行算力都是充裕的；
		- 目前无法靠堆硬件直接压缩的，是串行 HBF 访问。
		- 可以增加 “冗余计算 + 冗余I/O” 来最大化设备上的ANNS吞吐 + 最小化latency

- A，优化串行轮次
	- 单个page内的复用，考虑page 内的 图连通性 + distance 来放置在同一页，这个工作有Existing works [Starling](https://arxiv.org/html/2401.02116v1)； Starling已经尝试提供 page 内的neighbors 重用；
	- 最大化 page 内的 neighbors overlap  和  最小化搜索依赖round （从node A宅开访问 A 的neighbors 称为一轮） 不是一个目标
	- page 内的数据放置  不仅要关注距离，更要关注 query 的搜索路径，只有能减少缩短路径的放置才是有效的
		
		![277](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20180%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cline%20x1%3D%22170%22%20y1%3D%2224%22%20x2%3D%2260%22%20y2%3D%2280%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Cline%20x1%3D%22170%22%20y1%3D%2224%22%20x2%3D%22170%22%20y2%3D%2280%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Cline%20x1%3D%22170%22%20y1%3D%2224%22%20x2%3D%22280%22%20y2%3D%2280%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Cline%20x1%3D%2260%22%20y1%3D%2280%22%20x2%3D%2225%22%20y2%3D%22142%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Cline%20x1%3D%2260%22%20y1%3D%2280%22%20x2%3D%2290%22%20y2%3D%22142%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Cline%20x1%3D%22170%22%20y1%3D%2280%22%20x2%3D%22170%22%20y2%3D%22142%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Cline%20x1%3D%22280%22%20y1%3D%2280%22%20x2%3D%22250%22%20y2%3D%22142%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Cline%20x1%3D%22280%22%20y1%3D%2280%22%20x2%3D%22315%22%20y2%3D%22142%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Ccircle%20cx%3D%22170%22%20cy%3D%2224%22%20r%3D%2214%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.18%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2228%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Ev%3C%2Ftext%3E%3Ccircle%20cx%3D%2260%22%20cy%3D%2280%22%20r%3D%2214%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.18%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%2260%22%20y%3D%2284%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Ea%3C%2Ftext%3E%3Ccircle%20cx%3D%22170%22%20cy%3D%2280%22%20r%3D%2214%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.18%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2284%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Eb%3C%2Ftext%3E%3Ccircle%20cx%3D%22280%22%20cy%3D%2280%22%20r%3D%2214%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.18%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22280%22%20y%3D%2284%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Ec%3C%2Ftext%3E%3Ccircle%20cx%3D%2225%22%20cy%3D%22142%22%20r%3D%2214%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.18%22%20stroke%3D%22%233b82f6%22%2F%3E%3Ctext%20x%3D%2225%22%20y%3D%22146%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Ed%3C%2Ftext%3E%3Ccircle%20cx%3D%2290%22%20cy%3D%22142%22%20r%3D%2214%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.18%22%20stroke%3D%22%233b82f6%22%2F%3E%3Ctext%20x%3D%2290%22%20y%3D%22146%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Ee%3C%2Ftext%3E%3Ccircle%20cx%3D%22170%22%20cy%3D%22142%22%20r%3D%2214%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.18%22%20stroke%3D%22%233b82f6%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22146%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Ef%3C%2Ftext%3E%3Ccircle%20cx%3D%22250%22%20cy%3D%22142%22%20r%3D%2214%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.18%22%20stroke%3D%22%233b82f6%22%2F%3E%3Ctext%20x%3D%22250%22%20y%3D%22146%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Eg%3C%2Ftext%3E%3Ccircle%20cx%3D%22315%22%20cy%3D%22142%22%20r%3D%2214%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.18%22%20stroke%3D%22%233b82f6%22%2F%3E%3Ctext%20x%3D%22315%22%20y%3D%22146%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Eh%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22174%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3ERound%201%20%E2%86%92%20Round%202%20%E2%86%92%20...%3C%2Ftext%3E%3C%2Fsvg%3E)![](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20126%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%2215%22%20y%3D%228%22%20width%3D%22310%22%20height%3D%22105%22%20rx%3D%228%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.06%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2225%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20font-weight%3D%22600%22%20fill%3D%22currentColor%22%3EMaterialized%20Neighborhood\(v\)%3C%2Ftext%3E%3Crect%20x%3D%2227%22%20y%3D%2236%22%20width%3D%2265%22%20height%3D%2228%22%20rx%3D%224%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.17%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%2254%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Ea%3C%2Ftext%3E%3Crect%20x%3D%22100%22%20y%3D%2236%22%20width%3D%2265%22%20height%3D%2228%22%20rx%3D%224%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.17%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22132%22%20y%3D%2254%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Eb%3C%2Ftext%3E%3Crect%20x%3D%22173%22%20y%3D%2236%22%20width%3D%2265%22%20height%3D%2228%22%20rx%3D%224%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.17%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22205%22%20y%3D%2254%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Ec%3C%2Ftext%3E%3Crect%20x%3D%22246%22%20y%3D%2236%22%20width%3D%2265%22%20height%3D%2228%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.17%22%20stroke%3D%22%233b82f6%22%2F%3E%3Ctext%20x%3D%22278%22%20y%3D%2254%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Ed%3C%2Ftext%3E%3Crect%20x%3D%2227%22%20y%3D%2270%22%20width%3D%2265%22%20height%3D%2228%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.17%22%20stroke%3D%22%233b82f6%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%2288%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Ee%3C%2Ftext%3E%3Crect%20x%3D%22100%22%20y%3D%2270%22%20width%3D%2265%22%20height%3D%2228%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.17%22%20stroke%3D%22%233b82f6%22%2F%3E%3Ctext%20x%3D%22132%22%20y%3D%2288%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Ef%3C%2Ftext%3E%3Crect%20x%3D%22173%22%20y%3D%2270%22%20width%3D%2265%22%20height%3D%2228%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.17%22%20stroke%3D%22%233b82f6%22%2F%3E%3Ctext%20x%3D%22205%22%20y%3D%2288%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Eg%3C%2Ftext%3E%3Crect%20x%3D%22246%22%20y%3D%2270%22%20width%3D%2265%22%20height%3D%2228%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.17%22%20stroke%3D%22%233b82f6%22%2F%3E%3Ctext%20x%3D%22278%22%20y%3D%2288%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3Eh%3C%2Ftext%3E%3C%2Fsvg%3E)
	
	- 调研方法A: 利用一部分query作为训练集，来识别在retrieval时会一起访问的nodes，尝试将他们放在一个page中，来看性能优化
		- Text2Image-10M 数据集，100k训练集，10k测试集合
		- Recall@10 = 95%时，平均减少：
			- 平均减少 24.8% 的读page；
				- page数是怎么减少的
			- 调度的（一次读 + 一次kernel） 次数减少33.9%；  
			- 代价是GPU上的distance computation增加了 64.12%
			- Latency 层面降低 **26.23%** (20.07 ms  -> 14.80 ms)： 
			- 进一步分析发现:
				- 虽然计算次数增加，但是因为并行计算，实际上GPU上的distance computation latency反而减少了 41.87% (12.395 -> 7.205); 主要是GPU内核调用次数/batch从 8737.7 次 减少到 5031.5 次。
				- 读HBF page虽然减少较多，但是latency只减少了 5.35%
			- 主要进展来自：GPU小计算任务数量减少，每次任务算的更多；页面布局带来的优化较低（6.69%）
			![[Pasted image 20261203183630.png]]
			![[Pasted image 20261203183649.png]]

		- 26.32% 的一个遗留问题，并行度不足（A6000 84个SM）低batch_size 下使用的SM core只有 7.1 ～ 28.5%；  优化之后可以提升到 32.67%

- B, 主动消耗HBF的带宽  （不局限在page布局内部，而是扩展到更大的block）
	- 让搜索算法不断产生足够多、有价值的读取请求，从而利用 HBF 的高带宽？
	- 传统Graph ANNS:  发现候选 → 读取数据 → 计算距离 → 选择下一轮候选
	- 提前探索潜在的未来路径？
		- 按照距离，每次预取distance最近的相邻page 
			- Batch = 1, latency反而增加了 4.17%
			- 原因是有效率太低，只有约 3.92% 是后续被使用的
			- 计算v的同时，在取 v 的neighbor 的 neighbors；实际 hit 率太低
			- replay上限 73.93%;  replay优化空间是 31.6%
		


- Existing Works： https://arxiv.org/pdf/2603.01175
	- 针对IVF-PQ  with reranking
	- PQ 编码存储在HBM，GPU计算candidates；
	- GPU传输 candidates ID to HBF, HBF + 近存计算模块 做reranking，并返回最终 result ID
	![[Pasted image 20261026190517.png|323]]



		
- 重新思考 HBM / GDDR 的功能
	- 传统的HBM被用来存储：PQ / routing Graph / Hot Data
	- HBM中的信息能否让查询在 HBF 数据尚未返回时，不阻塞计算





- GPU + HBM+ HBF 设计之间的trade-off
	- 计算 与 I/O 之间的tradeoff  （一个是是否能够有足够多的请求？）
		- 实现相同的recall > 90%; 4-bit RaBitQ，精排 32 个  or  7-bit RaBitQ
		- 需要的请求page的请求数（要求带宽被有效利用）：理论上需要2048个并行读操作才能充分利用带宽
			$N_{requipred} = (3.072 TB/s * 20 us) / 4KB ~= 2048$
		- 简单的batch选择带来的问题是：随着并行度的增加，计算逐渐成为bottleneck；
		![[Pasted image 20261118200228.png|446]]
			- 优化GPU计算
				- 直接使用 RTX-A6000, 有效计算吞吐量 (FP32 峰值为 **38.7 TFLOP/s**，显存带宽为 **768 GB/s**)
					- FP32:  4.53 TFLOP/s
				- 参考 IVF-RabitQ 论文思路优化
					- 将访问同一个list 的查询放在一起计算 （GEMV -> GEMM）;  提高数据复用 + 计算强度
					- 使用 CUTLASS FP32 GEMM
				![[Pasted image 20261119192903.png|358]]
				- profile 发现 top10 操作占用 30% 的延迟开销
				![[Pasted image 20261120191903.png]]
				- 9.89 TFLOPS/s
				- 做kernel fusion （新增）
					- top-10 不需要全部结果，每个list处理top-k，最后再汇总比较最终top-10即可；
					- 取32即可不影响整体吞吐
					- 将top-k的 10.96ms 处理成 第一级选择 3.67ms 和 第二级 0.062 ms
					- E2E 吞吐提升到 12.54 TFLOPS/s

		- 多层精度预取（规则化数据，且容量小），逐步消除
			- 已经有相似的思路：Split-RabitQ （https://arxiv.org/pdf/2610.02652）；***放弃***
		- 页面布局；优化空间有限 + 已有工作；只能作为优化手段
			- batch_size = 64, BIGANN-1B数据，50000 candidates
			- GPU PQ计算时间：714.38 μs
			![[Pasted image 20261118174022.png|360]]
	
		- 请求调度，最大化 Bank 上的cache buffer
			- 需要找一个组合信号来识别I/O 或者 requests
			- 简单的batch放大即可 消除 tail Bank
			![[Pasted image 20261118174138.png|452]]
			![[Pasted image 20261118194750.png|426]]