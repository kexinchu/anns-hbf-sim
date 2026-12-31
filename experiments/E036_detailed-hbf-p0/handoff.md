# T125　详细读路径交接与复现

## 从源码到事件

在仓库根目录执行。确认 vendor/EventLab 与项目 pins.json 一致。这里使用已安装的 CMake 及 C++20 工具链，不修改 vendor，不运行外部下载脚本。更换运行 ID 时使用此前不存在的名称。

```sh
.venv/bin/cmake -S . -B build/e036 -DCMAKE_BUILD_TYPE=Release
flock /tmp/anns-hbf-e031-cpu.lock .venv/bin/cmake --build build/e036 --target hbf_detailed_read -j2
flock /tmp/anns-hbf-e031-cpu.lock .venv/bin/ctest --test-dir build/e036 -R '^detailed_read_contract$' --output-on-failure
E=experiments/E036_detailed-hbf-p0
D=$(mktemp -d)
flock /tmp/anns-hbf-e031-cpu.lock build/e036/hbf_detailed_read --mode split --burst-cap 1 < "$E/configs/prefix.tsv" > "$D/split.jsonl"
flock /tmp/anns-hbf-e031-cpu.lock build/e036/hbf_detailed_read --mode burst --burst-cap 1 < "$E/configs/prefix.tsv" > "$D/burst.jsonl"
python3 -B "$E/code/collect.py" my-replay-001 build/e036/hbf_detailed_read
python3 -B "$E/code/collect.py" analyze "$E/results/my-replay-001/raw" "$D/summary.csv"
python3 -B "$E/code/bounds.py" derive "$D/bounds.csv"
```

collect.py 在内部获取同一项目 CPU 锁，勿在外层重复加锁。它复制实际执行的二进制，保留每组参数、输入、错误文本和原始 JSONL，生成对应的 analysis/<运行 ID>.csv。依赖 Python 3.11 或更新版本的标准库。inputs.json、两个 TSV、design.json 足以重放小样本。loads.json 足以重建条件上界。可选的原始数据溯源需要既有 E032 本地归档与 NumPy，按下列命令只向空目录写入。

```sh
python3 -B "$E/code/sample.py" "$D"
flock /tmp/anns-hbf-e031-cpu.lock env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B "$E/code/bounds.py" extract "$D/loads.json"
for name in inputs.json prefix.tsv holdout.tsv loads.json
do
  cmp "$E/configs/$name" "$D/$name"
done
```

## 输入与时钟

- 输入是每行三个无符号十进制整数。全局 4 KiB 页号、首 64 B 扇区、所需扇区数。单条记录必须位于一页内。E032 小样本取第一遍前两个不同 B64 批次各自前 64 条，源文件每条是两个小端 32 位字 x 和 z。页号为 floor(x/64) × 16 + z mod 16，首扇区为 x mod 64，扇区数为 16 × floor(z/16)。记录顺序不变，无重新映射。这个范围包含请求内可能的空洞，报告的 useful_bytes 表示线上请求范围字节，不等于最终有效向量数乘以向量长度。
- 固定 256 页每块，512 块每 bank。按全局页号从低位先后取模得到通道、bank、die、行、块。每个块从第 0 行顺序写到目标最大行。实际写传输、编程、缓存失效和 Host 回收全部完成后清空写 Host，读 Host 使用同一 Device。每个页内 64 B 扇区的符号 token 是其全局扇区序号加一。未读向量内容，无法证明向量值或召回率。
- 读时钟由首个父请求提交开始。输入保持单流原序，在逻辑完成时补一个页。不同通道或不同 ID 可以乱序完成。Host 在实际交接时占用一个 14 位 AXI ID，分片模式对同一父请求避免重用历史 ID，跨请求避免重用活跃 ID。每通道在途命令限制覆盖交接到整个响应返回。设备在实际接收时另占信用，到交付释放。读命令不与其他写入重叠，不用多条同 ID 在途或读组。
- 一次提交拆为多个单拍命令，或在设备能力、执行配置和 Host 同时允许时发一条页内 burst。缓存保存完整页，返回阶段按命令实际长度预留一个 egress 条目及对应字节，未获空间时保留缓存引用。每拍持有独立 token，接受到完整响应后再提交到 Host。没有每拍独立的接收器反压、拍间抢占、重置、故障注入、刷新、发热或包级重传。CLI 不对这些组合做声明。
- 日志按事件实际发生顺序写出，所有时间为相对首个读提交的整数 ps。submit、complete 的 id 表示父请求。handoff、accepted、response 带有 cmd 和全局唯一 attempt，accepted 来自 Device 接收事件，Host notice 再核对时刻。sense 系列与 core 共用物理操作 ticket。core 的 at_ps 为到达总线时刻，start_ps 与 end_ps 是预约区间。cache-hit、egress-ready、response-issue、beat、delivered 通过 attempt 关联。egress_bytes、egress_entries 是对应回调时该通道的总占用。beat 为线上到达，sector 为 Host 在末拍后一次性读取完整响应。summary 的 elapsed_ps 计至排空，测试核对它等于最后的逻辑完成时间。

## 全负载条件下界

[程序](code/bounds.py)只读取 E032 的地址、范围和批次边界，原实验时钟不进入计算。每个范围仅感测一次，之后的分片从缓存读出。假设开始无可复用热页、无跨批复用、两遍不重叠，每个批的计时覆盖本批全部设备服务，批内 64 条请求同时开始并同时完成。跨批可重叠。若更改复用、响应分批、访问顺序或到达定义，须重算，不能把结果当作实测预测误差。

对每批及每遍单独计数，取以下六类资源下界中的最大值。记 d 为一次 4 KiB Core 服务时长，单位 ps。payload 指有数据的返回序列化时长，按每条命令向上取整。

1. 最忙 bank 感测数乘以 tR + d。等待共享 Core 期间仍持有 bank，这一项忽略等待，偏乐观。
2. 最忙 Core 传输数乘以 d。实际分配按 die 对每通道总线数取余。
3. 最忙请求链路的命令数乘以 63 ps。
4. 最忙响应链路的所有 payload 时长之和。
5. 每通道的最少命令占用时间之和除以 MOCS，取最重通道。每条命令占用至少 163 ps 请求、100 ps 回传固定延迟及 payload 时长。每次冷感测再加 tR + d，每次缓存读取再加 100 ps。
6. 每范围至少占用 163 ps 请求、tR + d、该范围全部 payload、100 ps 回传固定延迟。将各范围下界之和除以 20,000 页 QD。

两遍下界相加后，2,048 次查询执行除以时长即 QPS 上界。32 个批下界等权平均给出平均响应的下界。只在上界小于 34,000 或下界大于 10 ms 时排除目标。未排除的配置仍须通过同配置测量、功耗和物理实现约束、完整 ANNS 执行与到达模型测试。门铃、控制器内存、打分、软件调度、热节流和维护不能在这份结果中视作已经完成。
