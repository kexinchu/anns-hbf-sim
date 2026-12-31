# LAION single-GPU scale comparison

## Workload and capacity

The serving device is an RTX 4060 Laptop GPU. Each arm has a 7 GiB GPU budget including the index and temporary allocations. The gates are Recall@10 ≥ 0.95 against exhaustive squared L2 and a mean arrival-to-answer time ≤ 10 ms. The full corpus uses the original LAION FP16 image embeddings with 512 dimensions. Exact reranking accumulates in FP32. Query IDs and database IDs have disjoint shard origins.

The 1M database contains the first million rows of official shard 0. The nested 10M database adds the first million rows of shards 2, 3, 4, 5, 6, 7, 9, 10 and 11. Shard 8 has only 642,675 rows. The source is the [official LAION embedding shard directory](https://deploy.laion.ai/8f83b608504d46bb81708ec86e912220/embeddings/img_emb/). Both sizes use 256 calibration queries and 1,024 held-out evaluation queries from shard 1. The 1M reference is the existing exhaustive ground truth. At 10M an exhaustive FP32 GPU scan keeps the best 32 for each query and orders them by FP64 distance on the CPU. Three independent calibration/test rows are additionally checked by scanning all 10M vectors with explicit FP64 differences.

All five arms use IVF and the same cuVS 7-bit RaBitQ candidate engine with INT8 DP4A for its long-code dot product. At 1M it has 1,024 lists. The 10M index contains 10,240 lists, trained as ten 1M partitions with a common rotation, concatenated into a single GPU index. One global centroid selection routes each query. This build is a partition-trained index, so the results describe this routing and training regime.

The 100M point uses an allocation admission test. The native arrays need 472 bytes per 512-D vector with 7 bits or 88 bytes at the minimum 1 bit. This includes 12 bytes of short factors, 8 bytes of extension factors and a 4-byte ID. The pinned native implementation allocates both types of factors even at one bit. Routing and temporary buffers add to those lower bounds. Both allocations exceeded the budget and returned CUDA out-of-memory on this device. No 100M corpus, recall, latency or throughput is claimed.

## Systems

- VRAM serves the top ten IDs directly from the compressed index. An additional 1M control keeps both the raw FP16 corpus and 7-bit index in VRAM and performs exact reranking. At 10M the raw payload alone exceeds budget.
- DRAM keeps the FP16 payload in warmed host memory, gathers only the selected vectors, transfers via pinned buffers and reranks on the GPU.
- NVMe reads aligned 4 KiB pages from the local ZHITAI Ti600 using Linux native AIO, O_DIRECT and 32 requests per wave. A page holds four vectors in original ID order. Batches deduplicate reads and transfer the payload to the GPU.
- HBF uses the same 4 KiB layout and deduplication. A calibrated read-only simulator supplies the page service time with 32 banks, two channels, a rolling queue depth of eight and 2.72 µs cold sense time. Its page buffers persist across batches. HBF service excludes host fixture access and staging-copy time. Search, page planning, GPU reranking, host/device synchronization and returning the answers are timed locally. The model does not include background writes or refresh.
- The feedback arm reads the pages containing its first ten candidates and scores every shortlisted vector sharing those pages. It then requests previously unread pages for candidates whose approximate squared distance is within 0.002 of, or better than, the current exact tenth distance. That margin is a heuristic. Held-out recall determines admission. Fixed and feedback arms use the same layout. Two additional arms force a 256-candidate ceiling for both policies.

## Load and interpretation

A disjoint calibration set selects the smallest tested nprobe, then the smallest R, attaining 95.7% recall for each policy. The fixed-R grid is 10, 16, 32, 64 and 256. The feedback grid starts at 16. The 0.7-point cushion is used during tuning only. Every point in the figure must meet the 95% gate on 1,024 held-out queries.

A single FCFS server processes complete microbatches. Eligible batch sizes are 1, 8, 32, 64 and 128. All waiting from scheduled Poisson arrival through batch formation, queueing and answer completion counts toward latency. A service-time replay screens batch sizes, then the best two are tested under open arrivals at several offered rates. GPU, DRAM and NVMe arms use wall-clock arrivals. The HBF arms issue fresh GPU searches and execute the feedback loop at each batch, advancing a virtual open-arrival clock by measured non-media service plus simulated HBF service. The backed data supplied to exact GPU reranking are actual vectors.

Each selected operating point is then checked with two new seeded 8-second arrival traces, cycling the held-out workload. The initial 20% of each run is discarded. A point passes when both seeds have mean latency and second-half mean latency ≤ 10 ms, server utilization < 100%, and completed QPS ≥ 97.5% of offered QPS. Failed points are reduced in 5% steps. A screened alternate microbatch size can also qualify. CSV QPS is the highest retained tested offered rate from that procedure, and completed QPS is also exported. Finite load steps, laptop clock variation, and the absence of cross-batch pipelining limit interpretation of small differences. These are short steady-load checks on one configuration.

Each inference process opens the implementations of all backends, but only the selected path performs payload reads. The native reader keeps a host mirror of index arrays. The simulator uses host backing to supply true vector values for GPU reranking. There is no application-level vector cache across queries. The 1,024-query workload is reused during load testing.

The capacity test, load attempts, measured batch services, held-out recalls, page counts and selected parameters are in the scale results directory. The PNG and PDF use the same QPS axis in both throughput panels.
