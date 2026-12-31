# 事后追查突发读的第一个分歧

T134，2026-12-24 UTC。ecc-control-001 五组同时到达的均衡突发中，FlashLab 每个请求在逻辑入口平均等待 511 ns。固定版本的[入口时长](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/src/physical/hbf/hbf_config.hpp#L55)为 2 ns，[调度](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/src/host/hbf_controller.cpp#L4507-L4521)按整栈共享。当 512 页同到达时，若只有该处串行，平均等候 2 × 511 / 2 = 511 ns。EventLab 使用各通道的独立入口。

只改变**共同外部到达间隔**为 2 ns，地址、请求顺序、五个种子、二进制、所有命令和初态沿用上一轮。预期共享入口等待消失，吞吐偏差绝对值的中位数下降。到达变化也影响下游竞争，不能据此指定入口等待的独立贡献。即使缩小也不改变最初同时到达条件下未通过的结果。此项仅诊断，未取代留出集。项目锁内单线程，各输入一次，单进程 90 秒，无 GPU。
