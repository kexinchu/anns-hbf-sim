# Ragged GEMM 封装与证据边界

本地 `grouped_blas.py` 对应远端 `/dev/shm/kec23008-anns-distance-shapes-20261119/grouped_blas.py`。未修改既有 blas.py 或系统库。准备阶段只执行了CPU符号/属性检查、读取头文件、静态语法检查；GPU正确性和性能由主流程及author_exec按独占时段执行。库符号存在不等于已通过GPU调用。

环境：cloudsys02，`/home/kec23008/miniconda3/envs/gpu-anns`，nvidia-cublas-cu12包12.9.2.10；cublasGetProperty返回12.9.2。实际导出 `cublasSgemmGroupedBatched`、`cublasGemmGroupedBatchedEx`、`cublasGemmBatchedEx` 和普通GEMM；`cublasSgemmGroupedBatched_v2`不存在。原始host-only检查见 `grouped_blas_symbols.json`。

## 数据与接口

每个problem为 `(A,B,C)`：

- A：C-order `[M,K]`，底层等价列主序 `[K,M]`，opA=T。
- B：F-order `[K,N]`，opB=N。
- C：F-order `[M,N]`；输出为点积 `A @ B`，不是完整L2。
- lda=ldb=K、ldc=M；K为128或200；M/N正且32-bit范围。零工作须调用者明确过滤。
- grouping只按完全相同的 `(M,N,K)` 合并，不pad到最大形状。输出间不能重叠、不能与输入重叠；输入之间允许共享。FP32自然4B对齐，FP16 TC路径要求16B基址对齐。

```python
# Caller allocates/packs on the chosen stream and accounts those costs separately.
from grouped_blas import GroupedBlas
blas = GroupedBlas(stream=my_stream)  # default FP32, TF32 off
plan = blas.prepare([(A0, B0, C0), (A1, B1, C1)])
print(plan.preparation)
blas.execute(plan, 'grouped')   # true cublasSgemmGroupedBatched, one API call
blas.execute(plan, 'bucketed')  # exact-shape SgemmBatched, singleton Sgemm
blas.stream.synchronize()
# Keep plan, matrices and handle alive while any dispatch/graph is pending.
blas.close()
```

默认FP32使用PEDANTIC_MATH=2，并设置NVIDIA_TF32_OVERRIDE=0。另提供FP32 `grouped_ex`，使用compute32F_PEDANTIC=69。host scalar pointer mode用于所有接口；不静默降精度或切换实现。不同形状可在一个grouped调用内出现；每组内部形状相同。[NVIDIA cuBLAS 12.9.2](https://docs.nvidia.com/cuda/archive/12.9.2/cublas/index.html#cublastgemmgroupedbatched)

BIGANN强基线另有FP16输入、FP32输出/累加：

```python
blas = GroupedBlas(stream=my_stream, precision='fp16_fp32')
# A/B float16, C float32; same orders/shapes as above.
plan = blas.prepare(problems)
blas.execute(plan, 'bucketed')  # GemmBatchedEx / singleton GemmEx
```

此路径使用DEFAULT_MATH | DISALLOW_REDUCED_PRECISION_REDUCTION（16）、COMPUTE_32F（68）、默认算法（-1），允许FP16 Tensor Core而禁用TF32；实际选用什么kernel仍需profiler证据。官方12.9.2 grouped-Ex支持表未列FP16输入/FP32输出组合，因此默认不将它当合法exact grouped基线。`probe_grouped_fp16_fp32(plan)`可在明确获准的GPU时段返回真实status；即使返回成功，仍需额外精确结果验证。绝不以FP16输出代替FP32输出。[NVIDIA grouped Ex支持表](https://docs.nvidia.com/cuda/archive/12.9.2/cublas/index.html#cublasgemmgroupedbatchedex)

## 准备与计时

`prepare`保留真实矩阵，不做数据pack或GPU距离计算。它记录host_metadata_wall_ns（形状/指针/安全校验/参数构造）、device_metadata_wall_ns（指针表分配、一次H2D、同步）及指针表字节。alias验证使用排序区间扫描O(PlogP)，不会引入O(P²)检查。数据读取、u8/FP32/FP16转换、query packing、output unpack、norm、topk与资源分配必须另行记录，不得借prepare外提从端到端口径删除。

普通Python循环周围的CUDA-event差值可能含提交间隙，不能当kernel-only。提供：

```python
cap = blas.capture(plan, mode='grouped', repeats=32)
record = cap.replay()
```

capture先warmup，然后把起止CUDA event显式作为external event节点放进同一graph，再捕获多次dispatch。重放的计时边界位于graph内部，避免Python逐dispatch提交间隙。返回`graph_gpu_span_ms`与每dispatch均值；它仍含设备/graph调度间隔，**不是所有kernel实际活动时长之和**，`kernel_only_ms=None`。真正kernel-only须由Nsight/CUPTI活动记录求和；不通过减去Python时间伪造。CUDA graph支持性须由现场smoke确认，失败直接报告，不fallback到Python计时。

所有cache/TMP路径须在/dev/shm；模块可`--inspect`而不创建CUDA handle。`--self-test`会启动GPU，由主流程安排：FP32混合K128/200、不同M/N、重复形状组；FP16精确模式以u8/D128整数dot验证。示例：

```sh
PYTHONDONTWRITEBYTECODE=1 python grouped_blas.py --inspect
# GPU commands below are prepared, not claimed executed by the implementer:
PYTHONDONTWRITEBYTECODE=1 python grouped_blas.py --self-test --precision fp32
PYTHONDONTWRITEBYTECODE=1 python grouped_blas.py --self-test --precision fp16_fp32
```

## 实现覆盖范围

提供的普通bucketed是单stream exact-shape batched/single GEMM；尚未比较multi-stream buckets、cuBLASLt算法调优、CUTLASS grouped、persistent kernels或不同数据pack策略。grouped不自动优于普通bucket；两种均应保留真实trace对照。图重放已冻结元数据，须与实际运行时准备及合法复用生命周期分开报告。此封装与符号检查不是“最强实现”证明。

## Caller stream preservation correction

`prepare` explicitly saves/restores the actual current stream through `.use()` and `finally`; it does not rely on `with self.stream` restoring a prior caller `.use()` selection. The old context pattern was experimentally found to reset current stream to 0 and race BIGANN's nonblocking H2D/BLAS/readback path. See `STREAM_ORDERING_AUDIT.md` and `GROUPED_STREAM_FIX_TEST.json`; the fixed wrapper hash is `a2baf726fac63e27f328d55710bf6702e03bbd83df55aac908ad2e20cd0ab95d`. Clients remain responsible for input readiness and consuming outputs on the correct stream or with explicit dependencies.
