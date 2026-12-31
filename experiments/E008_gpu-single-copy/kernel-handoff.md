# T017 · E008 CUDA 页表与直接打分交接

实施人 adaptive_budget，仓库 c58dd196480cca6343c08d92487a59fa3953a584。写入范围包括本交接及 [layout.cu](code/layout.cu)。原 [spann30_query.cu](../laion-ivf-rabitq/tier-frontier/spann30_query.cu) 在前，新增 CUDA 源码在后，单个 C++17 模块共享距离函数、分数键和 Top-10 参数。实现时两个文件 SHA-256 依次为 b3322e7d86556e54ec32edd57db98ee2d2c06e5af99727a89110cf6c61d3fcc7 与 84d6e3bb06d9433056807283fb67121e2d37d513a01be84f88f0416b4322aeb3。

## 启动与数据约定

- `meta` 每条为 int4，四列分别为原始列表页槽、行数、查询号、在全局逻辑记录表中的起始行。每条记录映射到一个 0 至 29,999,999 的 int32 物理向量位置。每页 4 个位置，各占 1,024 字节。按 `id_of_pos` 还原全局 ID。
- 批前清零 234,375 个 uint32 组成的位图。按列表启动 mark_pages，每块 256 线程。count_words、scan_blocks、emit_pages 分别使用 916×256、1×1024、916×256。局部和与块间和均为 int32，末块无效线程参与归约，sums[916] 存放总页数。emit_pages 将物理页严格按升序输出，slot 按页号反向索引。页描述符数组容量至少为本批可能出现的不同页总数，安全上界为总逻辑行数。slot 共有 7,500,000 个 int32，只对本批选中的页有效。
- stage_payload 的最后一个参数为 30M 个 int32 的 written，准备夹具之前清零。每列表一块 256 线程，按位置以 atomicCAS 选出一个 warp 复制实际 FP16 向量数据，避免同一 ID 在多个列表重复写入。原记录包含 4 字节 ID 和 1,024 字节向量。packed 每个槽 4,096 字节，只需填充本批真正用到的向量，未请求的同页兄弟由模拟器按整页计费。夹具准备与服务成本分别核算。
- indirect_top 以原先每 64 行一块、每块 256 线程，直接通过页索引访问向量。位置号的低两位决定页内偏移。使用原来的归约、键值与并列排序顺序，再接原 list_top 及 batch_top。同一 CUDA 流依次提交，保证页槽和夹具写入先于打分。

## 已做检查与交接范围

本任务没有调用 GPU。使用 `env OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -B -` 通过 ctypes 对 `build/laion-ivf/tools/cagra-26.06/nvidia/cuda_nvrtc/lib/libnvrtc.so.12` 调用 nvrtcCreateProgram、nvrtcCompileProgram，两个源文件直接拼接，参数为 `--std=c++17 --gpu-architecture=compute_89 -I/home/kexin/DAC-2027-archive-20261211/.venv-cua/lib/python3.12/site-packages/nvidia/cuda_runtime/include`。编译返回 0，日志为空。

以单线程 NumPy（种子 11017）验证相同区块划分与前缀算术，空请求、含 31/32 和块边界及最后一页的 28 个重复请求、200,000 个随机请求分别恢复 0、7、197,316 个唯一页，顺序均与 numpy.unique 相同，脚本退出 0。该检查仅覆盖 CPU 算术。当前 CUDA 的实际运行、与 E004 页集的对照、逐批 ID 一致性及显存和计时，归 T016 执行并由 T018 独立复核。后续以 E008 的 run.json 和复核报告为准。
