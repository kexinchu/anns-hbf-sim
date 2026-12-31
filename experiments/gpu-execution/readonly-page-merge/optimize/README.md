# BIGANN 只读页放置与 GPU 分组优化

沿用[两条原始路径的实验](../hbf-replay/README.md)，保持候选 ID、平方 L2、top-10 和 64 个 4 KiB 页框。这里额外允许离线重排和无损编码。比较原始两条路径所得的 12.2% 只衡量固定 FP32 布局下的跨查询合并。

## 验证结果

在独立的 8 批上，2.72 µs 感测时间、全局 QD 8、FIFO 提交时，原始排序合并的批延迟中位数为 720.76 µs，新实现在同批上为 315.76 µs。逐批计算后净省 408.68 µs，中位数降幅 56.39%，8 批均获益。两者的填充总数分别为 13,952 与 6,016。[逐批收据](evidence/validation.csv)

| 独立批次，2.72 µs / QD 8 | 批前 GPU 分组中位数 | GPU 本地总时间中位数 | 端到端中位数 |
|---|---:|---:|---:|
| 原始 FP32，逐候选查缓存 | 0 | 56.83 µs | 800.79 µs |
| 原始 FP32，排序合并 | 17.92 µs | 75.78 µs | 720.76 µs |
| 无损聚类布局，原子链表，页号分配，FIFO | 5.12 µs | 49.66 µs | 315.76 µs |
| 同一布局与链表，按实际用到的页均分，FIFO | 6.14 µs | 48.64 µs | 319.10 µs |
| 同上，按在途 bank 负载提交 | 6.14 µs | 48.64 µs | 307.17 µs |

最后一行由模拟器在已就绪请求中优先选择占用最少的 bank，同负载时按 FIFO。GPU 生成页清单、解码和评分的时间均实测，控制器选择就绪项的额外仲裁时间取零。在原始 8 批和主扫描的 15 个格点上，保持 FIFO 的方案相对原始排序合并，逐批降幅的中位数为 54.7%–57.3%。[原始批次完整扫描](evidence/original-grid.csv)

## 工作负载与选择过程

- 仍取 BIGANN 基库前 65,536 个向量。查询 0–255 重放原实验，256–383 用于参数选择，384–639 用于独立验证。1024–2047 只估计共访问和热度。聚类坐标来自基库本身。验证批次的精确距离和按 ID 破平局的排名全部与原始整数数据逐槽比对。
- 对 8 种初始布局、4 种格式和两种 bank 放置方式统计实际唯一页数。另比较 4 种簇规模和一个容量约束分配，共 84 种布局与编码组合。每次物理重排保留一份记录，以 32 位描述符把外部 ID 映射到字节偏移和编码类型。
- 延迟测试比较逐槽原子链表、warp 内先合并的链表、GPU 稳定排序和单 CTA 双调排序网络。另比较按页号分配 worker、按非空页均分、频率均衡条带、三种提交次序和常驻 8/16/32 个训练热页。热页从 64 个总页框中扣除，按预热后的有利情形取数，表内获选的两种方案均从冷缓存开始。[布局与 GPU 消融](evidence/tuning.csv) · [调度消融](evidence/schedulers.csv)
- 选择指标为 4 个调参批次在 2.72 µs、QD 8 的端到端中位数。固定 FIFO 时，最低为 317.47 µs。允许改变控制器仲裁时，为 307.82 µs。选择完成后复用固定布局和参数评估独立批次。样本为单机 RTX 4060 Laptop 与此仓库的 EventLab 配置。

## 实现

1. 离线在与粗筛候选相同的 16 维投影空间做 Lloyd 聚类，从平均 16 条记录的簇开始。连续放置同簇向量，使用独立训练请求的页热度，把整页均衡分配到 32 个 bank。任一向量完整位于单个 4 KiB 页内。
2. BIGANN 源坐标是 uint8。逐向量选原始字节、定长 7 bit（所有坐标小于 128 时）或 128 bit 非零掩码加非零字节序列，记录以 4 字节对齐。65,536 条记录共用 1,786 页，连续 FP32 形式为 8,192 页。每条记录另需一个 GPU 常驻的 4 字节描述符，共 256 KiB。
3. 每批在 GPU 清空页头，按候选 ID 查描述符，并把原槽位插入对应页的链表。每个独立页只发一次读。收到整页后，warp 按链表解码、对每个候选算精确距离，将结果写回原查询槽位，再执行 top-10。获选 FIFO 方案按页号模 64 指派页框。其页头约 7 KiB，两组逐候选的描述符和链表指针共 16 KiB。
4. CUDA Graph 以相同 L2 条件分别测分组和到 top-10 的总时间，每批 11 次。带时钟的另一个版本核对每个 worker 的确切缺页顺序，采 5 次，用无插桩时间校准。EventLab 在收到页最后一个成功响应后才释放信用。每条轨迹均通过零等待时钟恒等式，正式回放均核对每页 64 个响应。

## 复现

先按[回放说明](../hbf-replay/README.md)构建 `hbf_page_replay`。从仓库根目录运行以下命令即可用归档 GPU 轨迹复现独立批次，标准库 Python 即可运行。

```bash
d=experiments/gpu-execution/readonly-page-merge/optimize
w=build/page-opt
binary=build-replay/hbf_page_replay
mkdir -p "$w"
tar xzf "$d/evidence/gpu-traces.tar.gz" -C "$w"
python3 "$d/evaluate.py" "$binary" "$w/validation" "$w/check.csv" \
  --cache "$w/receipts" --batches 12 13 14 15 16 17 18 19 --qd 8 \
  --policy candidate grouped mixed-lloyd16-stripe_atomic_mod
```

回放原始 15 格时用批号 0 至 7、`--policy mixed-lloyd16-stripe_atomic_mod --sense-us .1 2.72 8 --qd 1 4 8 16 64`。在独立批次比较 bank 仲裁时使用 `--policy mixed-lloyd16-stripe_atomic_compact --scheduler fifo bank`。调参轨迹位于同一归档的 `final-tune`，批号 8 至 11。CSV 中的每个绝对时间以 ps 为单位。归档还包含布局筛选结果、每个测量的原始 CUDA 事件样本以及候选散列。[运行清单](evidence/manifest.json)

在支持 sm_89 的 CUDA、PyTorch 和 NumPy 环境中可从 BIGANN 数据重建图像并重新捕获时间。重新采样会产生新的 GPU 时间。

```bash
nvcc -O3 -std=c++17 -arch=sm_89 --shared -Xcompiler=-fPIC "$d/engine.cu" -o "$w/engine.so"
OPENBLAS_NUM_THREADS=1 python "$d/layouts.py" "$w" \
  --base /data/bigann100m-gate/base.prefix --queries /data/bigann100m-gate/query.bin
OPENBLAS_NUM_THREADS=1 python "$d/cluster.py" "$w"
python "$d/trial.py" "$w" "$w/fresh" --batches 12 13 14 15 16 17 18 19 \
  --policy mixed-lloyd16-stripe:atomic:mod mixed-lloyd16-stripe:atomic:compact
```

用 `trial.py --baseline-lib` 指向原始回放的 `profile.so` 可在相同的新批次上重新测两条原始路径。选择其他已生成的映射时，策略参数的形式为 `布局:分组:mod或compact[:常驻页数]`。
