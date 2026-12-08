# 整理后复验结果

3/3本项目CTest通过；以下仅为未校准模拟器对照，不是硬件性能。

| 对照 | 完成时刻 ps | 相对默认 |
|---|---:|---:|
| default | 6398125 | 1.0000 |
| one_slot | 7439375 | 1.1627 |
| slow_media | 13312500 | 2.0807 |
| slow_consumer | 15408750 | 2.4083 |
| late_producer | 8096250 | 1.2654 |

五组均核对相同语义top-k及字节/因果。慢介质、慢消费者、晚生产者必须增加完成时间；不要求单槽结果形成硬件通用单调性结论。

3种运行故障和2种轨迹破坏均被检出；输出目录复用、Python -O均被拒绝。

原始证据：`results/review-20261123T041132Z-ae8e4bca`。

失败日志：build-reviewed-failed.log（上游根路径假设）；build-reviewed-link-failed.log（补齐HBM address_heatmap链接依赖前）。

本轮上游回归：500/500通过（62.27秒测试墙钟，不是模拟硬件时间）。上游回归与本项目3组CTest分开统计，不能相加作为503条独立规范条款。
四个vendor commit均与pins.json一致且工作树干净。
