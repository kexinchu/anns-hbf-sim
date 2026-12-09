# LLM量化和GPU计算单元的关系

需要分别确认存储类型、乘法输入类型、累加类型、实际生成指令四件事。文件写INT4/FP16不能证明实际用了哪种运算单元。

- TensorRT-LLM的W4A16/W8A16是weight-only：权重按INT4/INT8压缩，activations是FP16/BF16，在matmul中在线反量化。压缩收益首先包括减少权重读取字节，不代表矩阵乘法一定按INT4执行。[官方precision说明](https://nvidia.github.io/TensorRT-LLM/reference/precision.html)
- Marlin是具体可检查的例子：INT4权重经寄存器解包和half2操作转FP16，矩阵乘法调用 `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`。解包、scale、地址计算和数据搬运还使用普通GPU流水线；矩阵乘累加使用Tensor Core。[原始kernel源码，mma/dequant函数](https://github.com/IST-DASLab/marlin/blob/master/marlin/marlin_cuda_kernel.cu#L81-L143)
- W8A8是权重和activation都为INT8，支持的实现可使用INT8 Tensor Core矩阵运算；量化方案名本身不保证实际kernel一定采用该路径。
- 新硬件上的FP8和NVFP4也可走Tensor Core。NVFP4是Blackwell支持的原生低精度格式，不能将其实现和性能套到A6000。[NVIDIA NVFP4介绍](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)
- 当前A6000属于GA10x/Ampere，具备FP16/BF16/TF32及INT8/INT4等Tensor Core路径，不能把它视作支持Hopper/Blackwell全部新浮点格式的硬件。[GA102官方白皮书](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf)

我们的Tensor实现采用FP16输入、FP32累加的WMMA，SASS确有HMMA，动态计数在Tensor分支为29822、SIMT分支为0。属于同一类Tensor Core计算硬件，但当前内存布局、矩阵形状和调度远未达到Marlin那样的优化；不能把“用了同一种硬件”当成“实现已经同样高效”。普通FP16对照则是FP16存储转FP32 SIMT计算，不是Tensor Core，也不是原生INT4算术。
