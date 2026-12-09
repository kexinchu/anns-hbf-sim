# 开源开发入口（2026-11-23）

后续开发的权威工作树：`../anns-hbf-sim`。
公开仓库：https://github.com/kexinchu/anns-hbf-sim
本审计目录保留初始运行、失败轨迹和研究证据，不作为第二个发布分支。

发布包含独立协议参考机、逐命令差分、有限Core及有界PC级HBM并发。
新增超时测试暴露参考机对擦除生命周期的两项遗漏，失败原始数据保留于
build-release-check/protocol-validation 与 results/timeout-diff-v2。
修正后的16种子共12504步通过，results/timeout-diff-v3保留完整比较。
性能门保持关闭。
