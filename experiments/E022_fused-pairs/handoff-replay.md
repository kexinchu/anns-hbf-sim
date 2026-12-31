# T060 · 按段计费的 HBF 回放交接

2026-12-17 UTC，执行人 replay。工作区 c58dd196480cca6343c08d92487a59fa3953a584。指标和输入来自固定的 E016–E021 归档。只交付本文件及 [replay.py](code/replay.py)，不修改历史源文件、数据、项目总表或任务单。CPU 用本机 Linux 6.8.0-147-generic、Python 3.12.3、NumPy 2.4.3、g++ 13.3.0，最多 2 线程，持 E022 CPU 锁。没有使用 GPU 或网络。正式 CUDA 采集与模拟由 T062 登记运行。

## 交付

[控制时钟](../E021_software-feed/code/service.cpp)保留 2 × 2 GiB 全局池、B64/W2、滚动 20,000 信用、单 GPU、按原序到达和每遍独立排空。原时钟按列表引用数加权一个批次级的无争用和争用时间。E022 传入的是每段的绝对计费，避免对已去重的计算再次乘上原始列表引用比例。

- 保留 E021 的编译、调度与[校验入口](../E021_software-feed/code/test_service.py)。运行时复制原服务源到新输出目录的 clock.cpp，修复头文件路径，并仅将忙时下界 `tt(frac*m[6])` 改为 `tt(frac*m[6]+w[4])`。批次的 m[5] 和 m[6] 均置零。w 按完成通知、无争用评分、归并与释放等尾部、0、接收争用时评分下界、0 排列。接收写入相交部分按原 E021 规则积分，忙时不小于无争用时间。原完整合并和释放时间包含在 tail_ms。每批上游时间为 front_ms + prep_ms + 0.010 ms。
- 输入 CSV 的唯一键为 ref_run、case、path、i、j。ref_run 为 main-001 或 confirm-001，case 的 control 行触发 E021 逐项校验，path 取 full 或 span，i 是 E016 轨迹编号，j 取 0、1。每组必须有 64 行。每批两行重复同一 front_ms、prep_ms 以及相对 E021 同路径增加的总驻留 extra_bytes，后者按峰值计入 7 GiB。free_ms、busy_ms、cq_ms、tail_ms、scored 为逐段绝对量。scored 表示逻辑距离求值次数，单独用于核算向量读载荷。
- 页号及引用从 E016、E019 读取，逐批检查 E020 物理页号散列、掩码直方图、不同向量数、逻辑列表引用总数。总计 31,143,678 页，80,870,579 个原列表引用，68,008,274 个批内不同向量。连续范围回传从最低到最高被选择行。有效带宽分子对所有方案保持固定。
- 输出 grid.csv、timeline.npz、clock.cpp、clock.so。时间线的 key 由 case 和 path 用下划线拼接，在同时出现两个 ref_run 时前置 ref_run 以区分。日志第 20、21、22 列采用从零开始的编号，分别改为 busy_ms、0、free_ms，仅作诊断。其余 23 列含所有时间边界、队列、引用和时钟状态与 E021 同义。每个方案另存 _stat、_meta 和 _work 数组。grid 里的 passed 表示显存、每遍均值 10 ms 与每遍有效带宽 1 TB/s 门槛，不判定同召回及相对控制增益。recall 是固定轨迹的值，须另查正式 GPU 精排结果能否逐 ID 复现。hbm_payload_gbs 只算回传向量写入加每个逻辑评分读取 1 KiB，未扣缓存命中，不含索引及元数据流量。

## 复测与退出码

从项目根目录执行，检查在临时目录内生成独立账单和时钟，用 E018 的原始分段费用与 E021 的路由前端复原对照。运行不创建正式归档，临时数据在进程结束时回收。

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
E=experiments/E022_fused-pairs
flock /tmp/anns-hbf-e022-cpu.lock nice -n 10 .venv/bin/python -B "$E"/code/replay.py --check
```

首次检查退出 1。该版本把旧日志中用于记录释放单项费用的第 21 列纳入比较，现有账单把该费用合并在 tail_ms，诊断列是 0，64 个单元不同。修正为仅排除这三个已重新定义的诊断列后，上述命令退出 0。八遍共 124,574,712 页，四个控制的所有时间边界、调度及各遍 10 项统计逐位一致。所列数值是回归检查恢复的 E021 值。

| E021 标定 | 取页 | QPS | 平均 ms | 有效 GB/s |
|---|---|---:|---:|---:|
| main-001 | 整页 | 32,629 | 3.8375 | 1,109.52 |
| main-001 | 连续 | 34,108 | 3.6601 | 1,159.82 |
| confirm-001 | 整页 | 32,920 | 3.8028 | 1,119.43 |
| confirm-001 | 连续 | 34,462 | 3.6216 | 1,171.84 |

额外的两段小例子在同一 CPU 锁下单独通过，退出 0。按 E021 误差公差检查费用守恒，首段输入忙时 40 µs、无争用 20 µs，在接收重叠时额外 20 µs。设两者相等则无额外开销，第二段忙时 7 µs 低于无争用 13 µs 时采用 13 µs。可用下列等价命令复查。

```sh
flock /tmp/anns-hbf-e022-cpu.lock nice -n 10 .venv/bin/python -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
sys.path.insert(0,'experiments/E022_fused-pairs/code')
from replay import compile_absolute,call,validate
with TemporaryDirectory() as tmp:
    engine=compile_absolute(Path(tmp))
    g=32768
    m=np.array([[1,2*g,2*g,0,.001,0.,0.,0.,0.,0.]])
    def one(busy):
        w=np.array([[.001,.020,.003,0.,busy,0.],[.001,.013,.004,0.,.007,0.]])
        args=(m,w,np.arange(2*g,dtype='i4'),np.ones(2*g,'i4'),np.full(2*g,4,'u1'))
        a,s=call(engine,g,2*g,1,args)
        validate(g,2*g,1,args,a,s)
        assert np.array_equal(a[:,16],np.array([.020,.013]))
        assert np.array_equal(a[:,17],np.array([max(.020,busy),.013]))
        return a,s
    a,s=one(.040)
    b,t=one(.020)
    assert a[0,12]>0 and not any(b[:,12])
    print('PASS',a[0,12]*1e3)
PY
```

## 后续

T062 在项目锁与新的已登记运行目录下调用 `replay.py OUTDIR BILLSCSV`，以正式原始 GPU 校验和费用表为准。T061 独立审核数值与模型边界。本交接只证明模拟器能够复现当前对照，未判定融合实现的实际增益，也未在目标 H200 上执行。
