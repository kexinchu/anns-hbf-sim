"""Publish all SLA failures, bytes and grouped bill components for E028."""
from report import *
from io import StringIO
d=StringIO()
def line(*s):print(*s,file=d)
def rows(file):
    with (a/file).open() as f:
        return [{k:(v if k in ('case','run','kind') else float(v)) for k,v in r.items()} for r in csv.DictReader(f)]
def table(head,body):
    line('| '+' | '.join(head.split())+' |')
    line('|'+'---:|'*len(head.split()))
    for cells in body:
        assert len(cells)==len(head.split()),cells
        line('| '+' | '.join(str(x) for x in cells)+' |')
    line()
def group(r):
    return f"{r['P']:.0f}/{r['grain']:,.0f}" if r['grain'] else '连续'
base,*allrows=rows('sweep.csv');best=rows('best.csv')[1:];controls=rows('controls.csv')
line('# E028　双页缓存与分阶段回传明细\n')
line('[实验与结论](../README.md) · [完整精度](sweep.csv) · [分遍数据](../results/grid-001/raw/passes.csv) · [分批时间](../results/grid-001/raw/batches.csv) · [计费明细](../results/grid-001/raw/bills.csv)\n')
line('P 是每条 1 KiB 向量首读的字节数。G 是一个反馈组最多包含的首读页数。每个精排段独立分组。连续范围基线一次回传，补读指标记为横线。回传量用十进制 MB，带宽用 GB/s。两遍各 1,024 查询，合计 31,143,678 次初读。\n')
line('## 每档 P 的工作量\n')
line('固定 P 后，反馈粒度和缓存状态只影响时间及感测次数。GPU 对每个查询与列表的归属独立计算下界，再合并仍需要回传的行。基线原始精排归属共 80,870,579 条。\n')
table('P（B） 首读B/页 补读页数 补读比例 省下完整评分 链路MB/查 有效MB/查 链路字节降幅',
 [[f"{r['P']:.0f}",f"{r['first_wire_B_page']:,.1f}",f"{r['supplements']:,.0f}" if r['grain'] else '—',f"{r['follow_pct']:.3f}%" if r['grain'] else '—',
    f"{r['scores_saved_pct']:.2f}%",f"{r['wire_MB_q']:.3f}",f"{r['useful_MB_q']:.3f}",f"{r['skip_pct']:.2f}%"] for r in [*best,base]])
line('## 每档 P 中达标且 QPS 最高的配置\n')
line('下表时间均为 µs/批。每批周期等于总服务时间除以批数。等待是 GPU 没有可执行任务的时间。判断含压实和补读发布。其他含完成检查、归并和释放。表中四舍五入后各项之和可能略有差异。\n')
table('P/G 前端 判断 组调度 精排 其他 等待 HBM争用 周期 相对基线增加',
 [[group(r)]+[f"{r[q+'_us']:,.1f}" for q in 'front decision scheduling score other wait stall wall extra'.split()] for r in [base]+best])
line('即使把额外分组调度、全部等页、HBM 争用都设为零，单 GPU 仍需执行前端、判断、评分和其他固定工作。下表只对该非抢占单 GPU 模型给出必要条件。负的判断预算代表其余 GPU 工作已经超过基线周期。\n')
table('P/G 基线允许的判断µs/批 当前判断µs/批 最少周期µs/批 乐观QPS上限',
 [[group(r),f"{r['feedback_budget_us']:,.1f}",f"{r['decision_us']:,.1f}",f"{r['no_wait_no_dispatch_us']:,.1f}",f"{r['no_wait_no_dispatch_qps']:,.0f}"] for r in best])
line('## 全部 35 个反馈点和同控制器基线\n')
line('达标按两遍均值各自 ≤10 ms 判定。P99 按查询加权，组批完成造成样本相关。有效带宽按本批真正需要的前缀和幸存后缀计，等工作量带宽把分子固定在连续范围的 34.004 MB/查。\n')
table('P/G 达标 均值1（ms） 均值2（ms） P99（ms） QPS 对基线 实际有效 链路 等工作量',
 [[group(r),'是' if r['passed'] else '**否**',f"{r['mean0']:.3f}",f"{r['mean1']:.3f}",f"{r['p99_ms']:.3f}",f"{r['qps']:,.0f}",
 f"{r['qps_change_pct']:+.2f}%",f"{r['useful_gbs']:,.1f}",f"{r['wire_gbs']:,.1f}",f"{r['equiv_gbs']:,.1f}"] for r in [base]+allrows])
line('## 补读与重复感测\n')
line('补读命中率 = 补读命中数 / 补读页数。每次补读命中避免一次重复感测。首次命中是跨批复用，单独处理。总感测次数 = 初读页数 − 初读命中数 + 重复感测。往返时间从对应前缀收到 ACK 到补读真正提交给 HBF，包含等同组其他页、等 GPU、判断与名额等待。\n')
table('P/G 初读命中 补读命中 补读命中率 免感测/查 重复感测/查 往返µs 其中等QDµs',
 [[group(r),f"{r['first_hits']:,.0f}",f"{r['hits']:,.0f}",f"{r['hit_pct']:.4f}%",f"{r['avoided_q']:.3f}",f"{r['repeat_q']:,.2f}",f"{r['ack_to_issue_us']:,.1f}",f"{r['qd_wait_us']:,.2f}"] for r in allrows])
line('## 同工作量的缓存与费用对照\n')
line('每行与相同 P、G 的双槽计费点比较。必命中只令补读跳过 sense，保留首读、QD、链路和 HBM。免费反馈同时免判断、压实、发布和分组费，仍付幸存精排。两类理想设定只做归因。\n')
labels={'no cache':'关闭','1 slot':'单槽','perfect suffix':'补读必命中','free GPU feedback':'双槽免费反馈'}
table('P/G 对照 命中率 QPS 对双槽 对连续 达标 平均ms 实际有效GB/s',
 [[group(r),labels[r['kind']],f"{r['hit_pct']:.3f}%",f"{r['qps']:,.0f}",f"{r['relative_to_2slot_pct']:+.2f}%",f"{r['relative_to_span_pct']:+.2f}%",'是' if r['passed'] else '否',f"{r['mean_ms']:.3f}",f"{r['useful_gbs']:,.1f}"] for r in sorted(controls,key=lambda r:(r['P'],r['grain'],r['kind']))])
(a/'tables.md').write_text(d.getvalue())
