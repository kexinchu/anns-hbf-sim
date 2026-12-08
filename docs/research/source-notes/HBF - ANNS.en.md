- Reference: https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf

HBF tries to lift NAND Flash from the traditional SSD storage tier into a high-capacity storage tier that connects directly to the GPU and provides TB/s-level read bandwidth. Its goal is to obtain all of the following at once:
- Aggregate read bandwidth close to HBM.
- The large capacity of Flash.
- A shorter data-movement path compared with loading models via SSD.
- Support for storing large-model weights, MoE Experts, multi-model Serving, and part of the KV Cache.

HBF is based on stacked NAND Flash, UCIe interconnect, bandwidth information
- Up to 16 independent channels; each channel accesses its own NAND Dies; cross-access is not allowed
![[Pasted image 20261026144158.png]]

![[Pasted image 20261026144931.png]]


HBF mechanisms
- Data placement: HBF's high bandwidth depends on fully parallel access across different Channels, Dies, and Banks; **4KB * N * 16** is the theoretical maximum bandwidth of an actual read: N is the number of Banks in each channel.
	![[Pasted image 20261026151912.png]]
	- A Plane reads one entire 4KB page on a Bank each time, then places it into one buffer of that Bank (2 * 4KB per Bank). At the same time, at most 2 most recently used full pages can be cached
		![[Pasted image 20261026195755.png|86]]

- Read/write granularity: writes must be 4KB, and addresses must be 4KB-aligned; reads can be from 64B to 4KB, in steps of 64B, but cannot cross a 4KB page boundary. A miss still requires one Core die sense; the page enters the buffer first, and 64 B is only the host-side granularity after buffering
	![[Pasted image 20261026152350.png]]
	- After loading into the cache on the Bank, the Host can read 64B at a time
	![[Pasted image 20261026152807.png]]

- HBF does not provide GC
	![[Pasted image 20261026154414.png]]

- Refresh (reliability): besides refresh after power-off, read disturb also triggers refresh: a physical block must be refreshed once after it has been read X times; this problem also exists in SSDs (the Read disturb problem). The difference is that a traditional SSD is controlled autonomously by the controller, whereas HBF now requires the Host to control it

So the workload HBF likes best is: large + read-heavy + predictable + burst-friendly

#### Why need HBF for ANNS
- Distance computation is well suited to execution on the GPU; but HBM capacity is limited, enough only to store PQ codes, and even storing PQ becomes insufficient as the data volume grows
- Storing the index in DRAM/SSD can provide enough capacity, but bandwidth is the bottleneck (it depends on data movement)
- GPU + HBM + HBF can fill the gap between storage capacity and compute

- Existing Works: https://arxiv.org/pdf/2603.01175
	- Targets IVF-PQ with reranking
	- PQ codes are stored in HBM; the GPU computes candidates;
	- The GPU transfers candidate IDs to HBF; HBF + a near-memory compute module performs reranking and returns the final result IDs
	![[Pasted image 20261026190517.png|564]]

#### New challenges brought by HBF mechanisms
- Bank cache buffer vs. read from NVMe
	- A traditional SSD has a unified cache that can cache global hot pages
		![[Pasted image 20261029192327.png|478]]
	- But the Cache Buffer on HBF sits inside each Bank, and each Bank has two 4KB cache buffers; when reading within one Bank, reading a third page will cause replacement
		- Reading the cache buffer, by bandwidth: 0.17 us
		- On a cache miss inside the bank, the bank reads 4KB of data from NAND WAL into the cache buffer in 12 us (https://arxiv.org/pdf/2608.25062); or 20 us (HBFSim); 
		- while GPU (RTX 4060) compute is just 24 us for whole 256 candidates
	 - Simple layout: uniform placement; overall latency will depend on the most occupied banks (256 vs. 4096)
		![[Pasted image 20261029203441.png|529]]
	- A better layout?
		- Look again at why it does not match expectations?
		![[Pasted image 20261031095632.png|509]]
		- Using the training dataset to guide data placement brought almost no improvement
		![[Pasted image 20261029195707.png|519]]
	- Concurrent read requests need to be combined to amortize the Bank wait cost; improve Throughput (a potential approach)
		- Consider request scheduling (batch)
		- In previous ANNS, each request is handled independently
		![[Pasted image 20261029204552.png|416]]

- Once bandwidth or I/O can keep up, the GPU can do more distance computation => add more parallel explore to shorten retrieval latency

- ANNS hot data (entry point + navigation nodes + hot pages) causes Read Disturb (the management granularity of Read Disturb is the NAND Block)
	- Hot data can be placed on HBM where appropriate
	- Read Disturb will still exist; how to resolve the resource contention between Refresh and ANNS retrieval?
	- Found Existing Work: https://arxiv.org/pdf/2608.25062 although it targets LLM Inference

#### Design
- Center on challenge 1 + 2: co-optimize data locality + I/O scheduling (channel, Die, Bank)
	- PipeANN needs to exist as a baseline
- For Challenge 3, this is a system - algorithm co-design direction, but it must consider Adaptive Exploration Width; simply increasing the Beam Search width has already been done


#### 有哪些 HBF 机制带来的新挑战
- Bank cache buffer vs. read from NVMe
	- 传统SSD有统一cache，可以缓存全局的hot pages
		![[Pasted image 20261029192327.png|478]]
	- 但是HBF 上的Cache Buffer在每个Bank 内，且每个Bank有2个4KB的 cache buffer，在一个Bank内读取时，读第三个page就会导致会导致替换
		- 读 cache buffer，按带宽 0.17 us
		- 读 bank 内的cache miss，bank 从NAND WAL读取4KB数据到cache buffer 12 us （https://arxiv.org/pdf/2608.25062）； or 20 us (HBFSim);  while GPU (RTX 4060) compute is just 24 us for whole 256 candidates
	 - 简单布局： 均匀排列；整体的latency will depends on 被占用最多的banks （256 vs. 4096）
		![[Pasted image 20261029203441.png|529]]
	- 更好布局？
		- 再看看为什么不符合预期？
		- 使用训练数据集来guide 数据分布，发现几乎没有带来提升
		![[Pasted image 20261029195707.png|316]]
	- 并发读取请求，需要组合并发请求来均摊Bank wait 开销；提升Throughput （potential的方法）
		- 考虑request调度（batch）
		- 以前的ANNS中，每个request独立处理

- 当带宽 or I/O 能够跟得上之后，GPU可以进行更多的 distance computation => 增加更多的并行explore来增大latency
	- 理论的吞吐量 （RTX-4060, 仅PQ计算）
	![[Pasted image 20261105202212.png|297]]

	- latency，考虑～3TB/s的高带宽，会发现在计算能力较低的 RTX 4060 (14.6 TFLOPS) 和 A100 (19.5 TFLOPS) 带宽收益已经超过计算  =>  不需要这么大的带宽；  但是对于  RTX 6000 Ada（91.1 TFLOPS）和 RTX PRO 6000 Blackwell（126 TFLOPS）；依然是读取数据成为瓶颈
	![[Pasted image 20261112192423.png|368]]
	![[Pasted image 20261112201517.png|374]]