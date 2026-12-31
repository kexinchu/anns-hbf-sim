# E038 T135　SG3 静态读入口及回归

2026-12-24 UTC。适配[详细读 CLI](../../../src/hbf_detailed_read.cpp)、[构建期扩展](../../../scripts/sg3_read_overlay.py)和[契约测试](../../../tests/sg3_read_contract.py)。默认行为沿用 E037。只做小样本功能测试，不在此处重估应用 QPS。

## 接口

- `--profile sk-hynix-3tb` 选择 [E037 的论文假设](../../E037_hbf-sg3-validation/README.md)，每模块 32 GiB，默认 16 模块，每模块 16 bank × 8 plane、两路各 128 GB/s 的 Core、2 µs 感测、100 ns 流水 ECC、端口 128 个读 ID、MOCS 4096、有效返回 192 GB/s、页内 burst。此处默认全局页窗口 20,000，区别于 E037 的 2048。显式选项可以放在配置名前或后。每模块几何固定，允许调整 `--tr-ps`、`--serial-bank`、`--qd` 和页读模式等条件。配置名只表示默认参数来源，复核按 JSON 第一行的所有实际值。
- `--anns-dlu 1` 接收逻辑全局页号、页内首个 64 B 扇区和连续扇区数，按每个模块内 DLU 低四位为 bank、接着三位为 plane 的 [E037 置换](../../E037_hbf-sg3-validation/code/run.py)送入 EventLab。`submit.logical_page` 是输入号，`submit.page`、传输地址与数据令牌使用置换后的页号。逻辑页号及扇区均从零开始。可配 `--timed 1` 追加相对测量起点的非递减发布时间，单位 ps。未发出的请求还须等待 QD、ID 和信用。
- `--preloaded 1` 把静态只读介质的初始值定义为全局物理扇区序号加一。NandMediaState::sample 在原有感测发起处完成边界和失效检查，将符号页写到调用方的临时存储，缓存和读引用再分别同步拷贝。该路径拒绝写入，不生成额外介质记录。只省略计时前的顺序预编程，不预热缓存。若显式用 `--warm 1`，仍必须通过真实预热读。未使用静态参数则沿用原顺序预编程。
- 访问声明 `friend class StaticBurstStream` 在构建目录内的 `hbf_eventlab/runtime/device_driver.hpp` 和 `hbf_eventlab/host/host_driver.hpp`。该声明只开放访问权限。批量应用实现的正确性和性能需要单独检验，本报告仅覆盖普通详细入口。

## 复现

从项目根目录选新构建目录。归档二进制 SHA-256 为 `c1e901f2fa9ae1843c7be7affcbff3ba9137907d10b968038fa2fcb623ae9a08`。CPU 构建最多两线程，功能复验一个线程、独占项目锁，无 GPU。对比原始事件需要同仓库已有的 E037 results 目录。

```bash
export PATH="$PWD/.venv/bin:$PATH"
d=build-e038-driver-check
p=experiments/E038_anns-sg3-replay/driver
cmake -S . -B "$d" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DANNS_BUILD_EXAMPLES=OFF -DANNS_CUDA_VALIDATION=OFF
cmake --build "$d" --target hbf_detailed_read --parallel 2
flock /tmp/anns-hbf-e031-cpu.lock ctest --test-dir "$d" -R '^(detailed_read_contract|sg3_read_contract)$' --output-on-failure --parallel 1
printf '17 0 1\n' | flock /tmp/anns-hbf-e031-cpu.lock "$d/hbf_detailed_read" --profile sk-hynix-3tb --anns-dlu 1 --preloaded 1 | diff - "$p/sample-001.jsonl"
python3 -B "$p/check.py" "$d/hbf_detailed_read" | diff - "$p/e037-regression-001.json"
```

## 结果与局限

[两项契约测试](tests-001.log)通过。129 个 DLU 覆盖地址置换的首个行边界，最高合法全局页的最后一个扇区返回 2³³。正常预编程与只读介质在独立 plane、同 bank 互斥、分片、热读四个样本中，排除预写造成的内部票号起始偏移后，逐事件及汇总相同。新增 9 个非法输入全部被拒绝。[旧版十条归档事件](e037-regression-001.json)在不传新选项时逐字节一致。样例的[完整事件](sample-001.jsonl)从逻辑页 17 读首扇区，置换到物理页 513，通道 1，die 1，返回时刻为 2160397 ps。

静态映像代表初态假设，不能验证擦写、介质寿命、错误恢复或真实向量内容。符号仅用于检查请求地址、拍序和返回完整性。2 µs、独立 plane 和链路效率的硬件证据限制继承 E037。不得把每个请求的返回时刻预先固定到另一套时钟。
