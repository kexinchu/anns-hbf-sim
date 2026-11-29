# 窗口瞬时 QD 审计修复

旧 windows() 仅约束占用积分平均值。red.json 的两个请求在 90–91 ps 同时在途，QD=1，窗口 0–100 ps 平均占用 0.11，旧审计错误接受。新审计对半开区间逐事件检查峰值，同刻完成可释放提交所需容量；它不能辨别同刻内部事件轮次的瞬时顺序。

测试：200 组独立逐整数时间格峰值差分、超容量负例、空闲掩盖突发反例、同刻合法复用、既有 32 个长流窗口积分差分全部通过。既有报告数值不变，不修改模拟器、输入、5% 门槛或链路版本。完整 CHECK 4KiB 长流仍未结束；本项不是其替代验收。

外部口径于 2026-11-29 再查：OCP v0.7.0 p16 Table 2 的 4096×75%=3072 GB/s 已含 AXI 效率；p32 SG2 写 raw 128、system 94 GB/s/module、16 modules。不能把有效带宽再任意加 16B 开销当规范事实。94×16=1504 与 Table 4 的 1536 GB/s 差异仍未解决。
https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/

RETRIEVE p4 IV.C 明确 sense 按 SG2 满 bank 吞吐拟合；Table II 为 2.72us。这不是独立实测时延，拟合峰值不能再次用作独立验证。原始全曲线输入/计时口径缺口仍在；本轮无拟合，验证数据不入拟合集。
https://research.ece.cornell.edu/retrieve/camera-ready/retrieve26-final50.pdf

提交前 CI 5ab684f / run 46255885913：faiss-closure success，cpu in_progress。未声明整轮 CI 成功。hardware_calibrated=false；paper_curve_reproduced=false；performance_ready=false。
