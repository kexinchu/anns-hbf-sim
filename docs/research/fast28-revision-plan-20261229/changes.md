# 首轮逐句提案

[修改计划](README.md) · [组合校读](assembled.md) · [审阅记录](review.md)

以 [主稿](../../../paper/main.tex#L27) 的 [§2.2](../../../paper/sections/background.tex#L30) 和 [§3.1](../../../paper/sections/motivation.tex#L59) 为准。两处替换共把 2 个英文句子改为 3 句，每句下保留中文注释。按英文源行空白分词，A1 增加 16 词，A2 增加 8 词。合计新增 1 行英文源文与 1 行中文注释。两处都只补足读者理解后文需要的信息。

## A1 · §2.2 · paper/sections/background.tex 第 30–31 行 · L3 替换

**问题与范围。** 上句说明页缓冲区未命中时要感测页面，下一段给出整页回传的例子。两者之间缺少主机接口允许的读取范围。补上单次回传的边界与步长，明确同一次读取中通道向 GPU 回传的字节可以少于一页。把对齐要求单列成句，避免把起始地址对齐误读为只约束长度。保留后文的并行读取条件和四向量示例。依据为 [OCP HBF v0.7.0 §4.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=15)。

原句

~~~tex
The channel then transfers the requested data to the GPU.
% 随后，通道将请求的数据传给 GPU。
~~~

建议

~~~tex
The channel can send the GPU 64~B to 4~KiB per read, all from one page~\cite{ocphbf}.
% 每次读取时，通道可向 GPU 回传 64 B 至 4 KiB 的数据，且不能跨页。
The starting address and length must both be multiples of 64~B.
% 起始地址和读取长度都必须是 64 B 的整数倍。
~~~

## A2 · §3.1 · paper/sections/motivation.tex 第 59–60 行 · L2 补充条件

**问题与范围。** 原句已有 GPU 总接收上限，新增的是模拟中可并行回传数据的通道数与单通道速率。读者由此能区分设备侧的供数条件与 GPU 的接收约束。只限定表 2 的模拟，保留上句的 2 µs 感测时间、下句的一批在途和后文的供数时间定义。依据为 [E057 的模拟设置](../../../experiments/E057_tuned-recall/README.md#L21)。

原句

~~~tex
The GPU could receive up to 3~TB/s from HBF.
% GPU 从 HBF 接收数据的速率上限为 3 TB/s。
~~~

建议

~~~tex
We modeled 16 HBF channels at 192~GB/s each and capped the GPU's aggregate receive rate at 3~TB/s.
% 我们模拟了 16 条 HBF 通道，每条为 192 GB/s，并将 GPU 的总接收速率限制为 3 TB/s。
~~~

## 保留原文

其余段落、数字、表注、图、公式、章号和引用条目均保留。A1 复用现有的 `ocphbf` 引文。A2 的通道数与观察 1 中的 16 条通道一致。§3.3 保留联合调优能否优于分别调优的问题，并说明刷新时机如何影响 HBM 空间复用。刷新仍是必须完成的工作，调度的额外价值单独验证。无需联动其他论文文件。
