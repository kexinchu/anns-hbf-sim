# T047 · 连续发页控制器

2026-12-16 UTC，media_sweep，H024/H025。新增 [controller.hpp](code/controller.hpp)、[controller_test.cpp](code/controller_test.cpp) 和本交接。仓库基线 c58dd196480cca6343c08d92487a59fa3953a584，g++ 13.3.0，C++17。实施者仅在 /tmp/anns-hbf-e019-controller.lock 内单线程运行小样本测试，未使用 GPU 或运行全量基准。协调者负责正式运行、元数据和分析。

## 接口和硬件假设

每个 Controller 实例代表整个 HBF。每个测量遍次创建一个实例，同一遍中的多个组和批次共享它。时间以 1/3000 ns 为一 tick，每毫秒 3,000,000,000 tick。沿用 [E016](../E016_batch-flow/code/media.cpp) 的全局 QD 20,000、20,000 个读单元、16 通道、4 KiB 页。每页按页号模 20,000 选读单元，模 16 选通道。感测 20 µs，单通道 192 GB/s，接收口 3,000 GB/s。三个阶段分别用 60,000,000、64,000、4,096 tick。调用方保证时间非负、非递减且后续完成时刻可用 int64 表示。

- `submit(at,page,tag)` 提交一个物理页，参数为 int64 时间、uint32 页号和 uint32 返回标记。调用前必须处理所有早于 at 的事件。调用方维护最多 20,000 个未收到落位确认的页，同时另行保证 GPU 页槽可用。重复页按独立请求收费。相同时间提交的页按调用顺序入对应读单元队列。
- `next_time()` 返回下一事件时刻，无剩余事件时返回 INT64_MAX。该函数不推进时钟。可在早于下个事件的时刻追加请求。
- `step()` 只处理一个事件。内部事件或空队列返回 −1。末字节落位返回该页的原 uint32 标记，提升为非负 int64，包含 0 和 UINT32_MAX。**只有此时归还 HBF 信用**。GPU 页槽须等消费完成再释放。所有同 tick 事件依次处理感测结束、通道结束、接收完成。各级内部相同结束时刻按该级实际启动顺序 FIFO，不按 tag 排。E016 未保存页身份，无法从其标量时钟推断同 tick 的唯一物理仲裁次序。这里显式固定一种可复现的 FIFO 仲裁，可能影响到达分组内的身份顺序。
- `busy(now)` 在处理完所有时刻 ≤ now 的事件后调用，返回从实例创建至 now 的累计接收忙时，单位 tick。在两个时刻各读一次并相减，可以得到包含两端部分页的精确区间写入占用，无需 E018 的桶内插值。只支持按时间向前查询。新提交页的感测耗时严格为正，因此当下提交不会修改已经计入的忙时。

## 实现与推导

读单元和通道分别维护等待队列。只将每个活跃资源的队首页送入服务，结束时转交下一阶段并启动该资源队列中的下一页。由于同级所有请求具有相同服务时长，按时间顺序启动的请求也按相同顺序完成。三个阶段各用一个环形事件队列，取三个队首的最小时间即可推进，单次提交、查询和事件处理均为 O(1)。最多 20,000 个页节点按落位确认回收，每个请求恰好产生三次事件。没有动态扩容或按批排空。

通道传完后，页的写入结束时刻为 max(前页落位时刻, 当前通道结束时刻) + 4,096。每个已安排写入都已在 now 或之前完成通道传输，因此已预约但尚未完成的部分在 now 之后没有空洞。累计接收忙时等于已安排写入页数乘 4,096 减去 max(最后预约结束时刻 − now, 0)。这种计算覆盖尚未获得 ACK 的部分写入。长期空闲不会累加额外时间。固定时长和同级非抢占 FIFO 是上述推导的前提，加入可变页长、多级感测时间或写入抢占后需重新推导。

## 自检与复现

从仓库根执行，两个版本分别和 E016 原文件、与 E017 [compile_clock](../E017_accelerator-scaling/code/landing.py) 同样的两处临时输出插桩对照。均退出 0。未改 E016 原始代码。运行时保留断言。

```sh
flock /tmp/anns-hbf-e019-controller.lock bash -e <<'CHECK'
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
src=experiments/E016_batch-flow/code/media.cpp
test=experiments/E019_continuous-feed/code/controller_test.cpp
trace=experiments/E016_batch-flow/results/gpu-001/raw/pages.i32
g++ -O3 -Wall -Wextra -Werror -std=c++17 "$test" "$src" -o "$d/original"
"$d/original" "$trace"
sed -e 's/const double\* ready_ms) noexcept/const double* ready_ms, Tick* trace) noexcept/' \
    -e 's/sink = std::max(sink, now) + landing;/sink = std::max(sink, now) + landing; *trace++ = sink;/' \
    "$src" > "$d/ticks.cpp"
g++ -O3 -Wall -Wextra -Werror -std=c++17 -DE019_CONTROLLER_TRACE "$test" "$d/ticks.cpp" -o "$d/with_ticks"
"$d/with_ticks" "$trace"
g++ -O1 -g -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer "$test" "$src" -o "$d/checked"
"$d/checked" "$trace"
CHECK
```

每版 20 条轨迹，合计 593,248 个 ACK。所有末页时钟逐 tick 对齐，插桩版每次落位时刻也逐 tick 对齐，2,684,313 次 busy 对照通过。对照值由完整 ACK 数加下一页已写入的部分计算，覆盖事件边界与下一事件前一 tick。原始版本还在 AddressSanitizer 和 UndefinedBehaviorSanitizer 下执行，退出 0，无诊断。样本包含空队列、同 bank、同通道、不同通道、QD 19,999/20,000/20,001、长间隔、错开发页、连续页、随机页、环形队列回绕和 E016 gpu-001 原页流的前 65,537 页。另有 4 页解析例，核对同 tick 仲裁与 tag 身份。tests 中的 E016 输出仅用于校验落位时钟，tag 的 FIFO 约定由解析例核对。

协调者 [order-001](results/order-001/run.json) 用相同头文件产生 B48 的 31,979,292 和 B64 的 31,143,678 个独立批次页序位置，运行成功。该轨迹仅描述各批空控制器起步的排列。在一批尚未排空时追加下一批，或者因页槽不足中途暂停，实际确认顺序必须由该次在线事件决定。控制器自检不承担精排结果、页槽回收策略、跨批 GPU 时序或最终吞吐判定。

|文件|SHA-256|
|---|---|
|controller.hpp|d24aa6d7a506bc393dbc953c7d3a1a46b62c0ae7bcdb6b7bda8600e3376e650b|
|controller_test.cpp|40b603dcd6aa5d19cce9316fcef07330fa6aff5730f56c68d11ed987efdd6c1b|
|E016 media.cpp|42ef67b8af5e6e05f6cc9aea026ba1aadf9b401543c06eb3ae0201bbaafe3849|
