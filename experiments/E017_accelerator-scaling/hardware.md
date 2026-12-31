# E017 单卡规格与推算边界

2026-12-16 UTC，T039。以下是 NVIDIA 公开规格及注明的换算。未在 H100、H200 或 B200 上执行检索。带宽用十进制 GB/s，1 TB/s = 1,000 GB/s。显存照厂商 GB 标签列出，实验上限另按 7 GiB = 7,516,192,768 B 核算。

| 单卡，未分区 | SM | 普通 FP32 TFLOP/s | 显存 | 显存峰值 GB/s |
|---|---:|---:|---|---:|
| [RTX 4060 Laptop](https://www.nvidia.com/en-us/geforce/laptops/compare/) | 24 | 9.03–14.56 | 8 GB GDDR6 | 256.032 |
| [H100 SXM](https://www.nvidia.com/en-us/data-center/h100/) | 132 | 67 | 80 GB HBM3 | 3,350 |
| [H200 SXM](https://www.nvidia.com/en-us/data-center/h200/) | 132 | 67 | 141 GB HBM3e | 4,800 |
| B200 SXM，八卡规格折算 | 148 | 75 | 180 GB HBM3e | 8,000 |

- 移动版规格表给出 3,072 个 CUDA 核、1,470–2,370 MHz 产品 Boost 范围和 128 位总线。用 [Ada 白皮书第 32 页](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=32)的每 SM 128 个 FP32 核推得 24 SM。按 [NVIDIA 的 FMA 计数](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)，峰值为 2 × 3,072 × 核心 GHz / 1,000。产品范围不能替代本机实测时钟。显存峰值按[历史 8,001 MHz](../baselines/ivf-shared-layout-2026-11-18/INGRESS_RESOURCE_AUDIT.md)和 [CUDA 最佳实践 §9.2.1](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#theoretical-bandwidth-calculation)计算，8.001 × 2 × 128 / 8。
- Hopper 采用产品页 SXM 栏。H100 SM 数见 [Hopper 架构图 3](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，H200 见 [NVIDIA go-nvml 的 H200 SXM5 模拟设备配置](https://github.com/NVIDIA/go-nvml/blob/main/pkg/nvml/mock/README.md#h200-family-hopper-architecture-132-sms)，后者是建模依据，产品页未列 SM 数。B200 的 [HGX FP32](https://www.nvidia.com/en-us/data-center/hgx/) 和 [DGX 显存及带宽](https://www.nvidia.com/en-us/data-center/dgx-b200/)总量分别除以 8，SM 数见 [NVIDIA MLOPart 文档](https://developer.nvidia.com/blog/boost-gpu-memory-performance-with-no-code-changes-using-nvidia-cuda-mps/)。

## 对 SPANN p35 的含义

[E017 参数](configs/model.json)取移动版产品 Boost 上端计算的 14.56128 TFLOP/s。H200 与该基准的普通 FP32 峰值比为 4.60 倍，显存峰值比为 18.75 倍，SM 数比为 5.50 倍。按 SKU 峰值建模，频率偏离另做敏感性检查。

[精排核](../E008_gpu-single-copy/code/layout.cu)调用[平方 L2](../laion-ivf-rabitq/tier-frontier/spann30_query.cu)。每条 512 维向量读取 1,024 B FP16，核心循环执行 512 次 FP32 减法和 512 次 FMA，约 1.5 FLOP/B，另有归约、间接访问及 Top-10。可分别按显存带宽与普通 FP32 峰值估计乐观下界，两个倍率不能相乘，也不能再乘 SM 数。主机、同步、依赖、原子操作和小批利用率需单列，Tensor Core 峰值不适用于该路径。

[E016 B20/W2](../E016_batch-flow/README.md)的有效向量占返回字节 53.03%。若每页都落显存、有效向量再从显存读一次且无缓存复用，持续回传 3,000 GB/s 需要至少 4,590.9 GB/s 共享显存读写。H100 峰值不足，H200 仅余约 209 GB/s 给其余流量。该例是持续满速的条件估算，实际突发、跨批重叠及片上直达会改变结果。独立 3,000 GB/s 接收是实验假设，产品页不能证明有相应 HBF 接口。
