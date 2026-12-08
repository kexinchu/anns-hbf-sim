最终报告：REPORT.md。完整远端证据：final_evidence.tgz；远端校验和与本地 SHA256 一致，见 BACKUP.json。

顶层 replay 和 trace_engine.so 为本次 cloudsys02 实验的 Linux 二进制，以便与 runs/manifest.json 的哈希一致；早先本地小规模验证使用的 macOS 二进制保存在 local-bin/。如要在其他平台执行，应重新构建。原始命令和列表记录的是实际远端绝对路径，迁移执行时须显式重映射，不应把迁移后的实验冒充原始运行。

CHECKS.json 为最终一致性验收；同一验收在本地解包后再次通过，日志见 local_final_checks.log。仅校准 GPU 阶段，物理 HBF 与原生 GPU 完整搜索仍未校准。
