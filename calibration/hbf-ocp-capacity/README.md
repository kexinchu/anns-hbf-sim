# 单栈 512 GiB 的可寻址容量与 NAND 块几何

OCP 表 3 的示例为 16 个 die、每通道 16 个 bank、4,096 字节页、每栈 512 GiB。第 11.5.1.8 节的坏块表描述支持 1、2、4 MiB 的 NAND 块。复算配置显式启用 `--ocp-512gib`，提供 16 个通道、每通道一个独立 die、默认速度档 3，并允许选择速度档 2。`--block-mib 1|2|4` 配置块大小，默认 1 MiB，对应每块 256、512 或 1,024 页。映像按需分配实际填入的向量页和 NAND 顺序写要求的块前缀。[OCP 表 3、表 4](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=17) · [OCP §11.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=121)

**容量如何计算。** 对设备发出的主机地址覆盖恰好 512 GiB。服务端要求显式传入 `--pool 每die块数`，从设备地址顶部划出完整的条带块行，并在这些行内从高地址放置所需池块。应用地址自 0 连续增长，其上限是第一行预留区起点。每行有 16 × 16 个物理块，每 die 的池大小为 16 的倍数时没有对齐空余。隐藏设备备用块通过 `--device-spares-per-bank` 单独添加。普通 `--ftl` 继续使用 2 GiB 应用窗口及原有备用策略。

| 每块容量 | 每块页数 | 应用窗口（每 die 备用 1 块） | 主机池 | 对齐余量 | 隐藏 NAND（每 bank 另配 1 块） |
|---:|---:|---:|---:|---:|---:|
| 1 MiB | 256 | 511.75 GiB | 16 MiB | 240 MiB | 256 MiB |
| 2 MiB | 512 | 511.5 GiB | 32 MiB | 480 MiB | 512 MiB |
| 4 MiB | 1,024 | 511 GiB | 64 MiB | 960 MiB | 1 GiB |

`CAPACITY` 依次返回导出字节、应用字节、主机预留字节、条带对齐空余字节、隐藏设备字节、原始 NAND 字节、页字节、块字节、通道数、每通道 die 数、每 die bank 数、速度档。`POOL` 保持以块为单位报告主机库存。

**真实载荷验证。** 三档块大小均检查 4 GiB 和 32 GiB 边界两侧，以及低 32 位完全相同、分别位于 0、4、32、256 GiB 区间的四个不同页面。给各页独立数据，触发高地址 CECC 搬移，并在复制第 1 页时注入一次 program failure。恢复后逐页读回每个地址及应用末尾 64 字节。选项中的高故障页号均置于容量选项之前。末个应用页迁至顶部主机池后，其目的地址覆盖设备导出的最后一个字节 549,755,813,887。1/4 MiB 用可重用故障验证实际最高物理页的字节，2 MiB 用不可重用故障验证相同主机可见地址可以进一步映射到隐藏块。每个已搬移的测试页均通过实际 NAND sense 坐标独立核验。

**冻结查询在高地址区。** 保留原始 corpus 页号间距，将真实 q0 映像整体平移至 480 GiB 起点，在低地址的同余页写入逐字节取反的对照内容。IVF 读取 256 页，图经过 24 轮读取 1,936 页，输入均为归档 CUDA 轨迹及间隔。每轮用原始页号和真实返回的字节计算 SHA。CPU 重新计算平方 L2，有序 Top-10 与原生 CUDA 和全库真值相同。查询后读回低地址对照，检查高位截断和别名覆盖。该实验验证地址和内容，未测量容量扩展后的实际硬件性能。

在仓库根目录运行，固定二进制 SHA256、每档库存与最高物理坐标见结果文件。

```bash
python3 tests/hbf_ocp_capacity.py \
  build/hbf-ftl-audit/rolling_page_server-ocp-capacity-d10a1bb1 \
  --out calibration/hbf-ocp-capacity/result.json
python3 calibration/hbf-ocp-capacity/laion_high.py
```

[高位边界与迁移](result.json) · [两条真实查询的逐轮数据](laion-high.json)
