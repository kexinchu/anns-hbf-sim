# E040 复核和重放

## 无需 GPU 的离线复算

仓库根目录运行。只需 Python 3.11 以上标准库，新建输出目录。校验每条记录在运行清单里的指纹，重算前台与维护完成时钟、响应均值、未完成数和前台截止时间余量。前台达标字段 timing_pass 只检查前台 QPS 和均值。重复运行请更换编号。

```bash
N=experiments/E040_sg3-sustain
python3 -B -S "$N/code/report.py" "$N/analysis/repeat-001" --archive "$N/analysis/result-002/ledgers.zip"
cmp "$N/analysis/result-002/summary.csv" "$N/analysis/repeat-001/summary.csv"
cmp "$N/analysis/result-002/pooled.json" "$N/analysis/repeat-001/pooled.json"
python3 -B -S "$N/code/chart.py" "$N/analysis/repeat-001/pooled.json" "$N/analysis/repeat-001/figure.svg"
```

[独立目录复算](../analysis/offline-001.json)使用压缩包原有的 code/report.py 子目录，输出逐字相同并拒绝被改写的迁写记录。首次测试将脚本单独移至浅层临时目录根部，触发目录层次解析失败。随后将目录解析延迟到本地打包阶段，[新版独立脚本](../analysis/offline-002.json)在浅层临时目录也已通过。两包的 26 行 summary.csv 完全相同。

离线包保留两组时钟实验和 GPU 定价的清单、控制计划、组时钟、迁写事件、统计和运行命令。不含全量 SQ、ACK、门铃和源媒体。完整检查见[独立审核说明](../verification/README.md)。[GPU 采集](../gpu/README.md)另需本机 E036 路由和 38.4 GB 媒体档案、RTX 4060 环境与已有仓库兼容库。

## 重建协议模型

```bash
N=experiments/E040_sg3-sustain
cmake -S . -B build-e040/cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-e040/cmake -j2
ctest --test-dir build-e040/cmake -j2 --output-on-failure
P=.venv/bin/python
B=build-e040/cmake/anns_sg3_replay
"$P" -B "$N/code/run.py" limits-repeat-001 base half pair bank port15 port20 sink25 loss110 --binary "$B"
"$P" -B "$N/code/run.py" refresh-repeat-001 batch8 slice8 meta slice1 auto8 --binary "$B"
```

两条脚本命令各自预约 CPU，最多同时运行两个单线程进程。都需要本地原始 E039 stable-001，维护时还使用已冻结的 gpu-002。首次 limits-001 使用启用维护前的可执行文件，refresh-001 使用增加维护后的版本。原始源文件、编译产物和清单由各自运行保存。未指定新开关时保留 E039 行为。

`--limits PARALLEL ISSUE_PS SINK_TICKS LOSS_PERMILLE` 放在 `--gpu-sq` 前，依次为每个公开 bank 的仲裁键数、每条指令的发令间隔、4 KiB 接收时间和原评分损失系数的千分比。PARALLEL 为 1 时原 STRICT 参数必须为 1，其他档为 0。不能据此改变物理 plane 个数或缓存。设置 `--maintenance POLICY PLAN` 时放在 `--limits` 前，限定完整 8 路、2 µs 无侧表的原始设计。计划由 [plan.py](plan.py) 从设备输出产生，32 行按 epoch 给出发布与 CQ 增量 tick，再给出任务数及每项 epoch、逻辑键和目标组首键。两份计划分别按遍次生成。

完整输出中 snapshots.csv 是已发布版本冻结的时刻，launches.csv 是 CQ 收费后提交维护请求的时刻。二者均记录此时已确认的页数和三分之一 ps 时钟。moves.csv 中后台事件使用 ps。physical.u32 按原发布序记录物理全局页号，ack.u32 按完成顺序记录零基序号。两个文件都采用小端 32 位整数。移除旧版本须同时具备完整新组和零引用，内核对重复页、过期代次和写失败有专门测试。
