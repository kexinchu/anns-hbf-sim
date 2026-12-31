"""Export the original 30M NVMe open-load trials without inferring missing rates."""
import csv
import json
from collections import Counter
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[4]
FIG = ROOT / 'experiments/laion-ivf-rabitq/scale256/figure'
GPU = 'build/strongnvme/30m.load.json'
CPU = 'build/strongnvme/cpu/30m.load.json'
PIPE = 'build/strongpipe/30m.load.json'
EXTRA = 'build/strongpipe/30m.extra.json'
OLD = 'build/laion-ivf/strict256/30m.nvme.load.json'
SEEDS = {'screen': (7017, 25017), 'confirmation': (12933, 84519), 'matched80': (12933, 84519)}


def read(path):
    return json.loads((ROOT / path).read_text())


def trials():
    loads = []
    for path, method in ((GPU, 'sync GPU'), (CPU, 'sync CPU'), (PIPE, 'pipeline CPU'),
                         (EXTRA, 'pipeline CPU'), (OLD, 'legacy GPU')):
        source = read(path)
        for phase, seeds in SEEDS.items():
            key = 'attempts' if path == OLD and phase == 'screen' else phase
            entries = source.get(key) or []
            if isinstance(entries, dict):
                entries = [entries]
            for index, entry in enumerate(entries):
                rounded = 'rounded_seed_means_ms' in entry
                data = entry.get('trials') or [{'lat_ms': x} for x in entry['rounded_seed_means_ms']]
                assert len(data) == 2
                pair_pass = entry.get('passed', all(t.get('passed', False) for t in data))
                for trial, (seed, t) in enumerate(zip(seeds, data)):
                    assert t.get('seed', seed) == seed
                    qd = entry.get('qd', {})
                    depth = 32 if path == OLD else 128
                    status = 'full'
                    passed = t.get('passed')
                    if rounded:
                        status = 'rounded_summary_only'
                        passed = True if pair_pass else None
                    elif t.get('aborted') or t.get('aborted_slo'):
                        status = 'terminated_lower_bound'
                        passed = False
                    elif passed is None:
                        passed = (max(t['lat_ms'], t['late_mean_ms']) <= 10 and t.get('busy', 0) < 1
                                  and t['completed_qps'] >= .975 * t['realized_offered_qps'])
                    workers = entry.get('workers', 2 if path == PIPE and phase == 'matched80' else 1)
                    rate = entry.get('rate', entry.get('rounded_rate'))
                    if path == PIPE and phase == 'matched80':
                        rate = read(GPU)['matched80']['rate']
                    rec = dict(device='Intel SSDPEKNU512GZ' if path == OLD else 'ZHITAI Ti600 1TB',
                               method=method, phase=phase, b=entry.get('b', 1), workers=workers,
                               qd_policy=qd.get('policy', 'per_slot'), raw_qd_per_slot=qd.get('raw',depth),
                               code_qd=qd.get('code',depth), nominal_qps=rate,
                               nominal_qps_precision='rounded in stdout' if rounded else 'as scheduled',
                               target_traffic_MBps=80 if phase=='matched80' else '', seed=seed,
                               record_type=status, trial_pass=passed, both_trials_pass=pair_pass,
                               source=path, source_location=f'{key}[{index}]' if key!='matched80' else key,
                               seed_index=trial)
                    for field in ('realized_offered_qps','completed_qps','lat_ms','late_mean_ms','p99_ms',
                                  'lower_bound_mean_ms','tier_MBps','completed_queries','completed_bytes','elapsed_ms',
                                  'active_GBps','busy','process_read_bytes','system_drive_read_bytes','system_drive_write_bytes',
                                  'process_read_MBps','device_read_MBps','device_write_MBps','device_mean_read_await_ms',
                                  'device_busy_fraction'):
                        rec[field] = t.get(field)
                    if path == OLD:
                        rec['completed_queries'] = t['n']
                    if status == 'terminated_lower_bound':
                        assert t.get('lower_bound_mean_ms',0)>10 and rec['lat_ms'] is None
                    if rec['completed_bytes'] is not None:
                        assert abs(rec['completed_bytes']/rec['elapsed_ms']/1000 - rec['tier_MBps'])<1e-6
                        assert abs(rec['completed_queries']*1000/rec['elapsed_ms'] - rec['completed_qps'])<1e-6
                    loads.append(rec)
                if not rounded:
                    assert all(x['trial_pass'] for x in loads[-2:]) == pair_pass
    return loads


def lower_bound(value):
    return '≥' + str(Decimal(str(value)).quantize(Decimal('0.001'), rounding=ROUND_FLOOR))


def table_pair(rows, path, phase, index, label):
    source_phase = 'attempts' if path == OLD else phase
    key = phase if phase == 'matched80' else f'{source_phase}[{index}]'
    a, b = [r for r in rows if r['source']==path and r['source_location']==key and r['phase']==phase]
    def display(field, bound=None):
        def value(r):
            if r[field] is not None:
                return f"{r[field]:.2f}"
            if bound and r[bound] is not None:
                return lower_bound(r[bound])
            return '—'
        return ' / '.join(value(r) for r in (a,b))
    both = a['both_trials_pass']
    return (f"| {label} | {a['nominal_qps']:.2f} | {display('completed_qps')} | "
            f"{display('lat_ms','lower_bound_mean_ms')} | {display('tier_MBps')} | {'通过' if both else '未通过'} |")


def all_trial_tables(rows):
    titles = {GPU: 'ZHITAI 同步 GPU 精排', CPU: 'ZHITAI 同步 CPU 精排',
              PIPE: 'ZHITAI 跨查询流水主扫', EXTRA: 'ZHITAI 流水补充短筛和独立复核',
              OLD: 'Intel 旧版 GPU 精排'}
    phases = {'screen': '短筛', 'confirmation': '复核', 'matched80': '同带宽'}
    lines = [
        '', f'## 全部 {len(rows)} 条逐种子轨迹', '',
        '每行对应一次试验。设定和实际到达率分列。应用带宽为该次观察窗口的物理页读取 MB/s。'
        '“—”表示原记录缺少该项。提前终止的行将最终完成 QPS、实际到达率和应用带宽留空，'
        '用 ≥ 显示向下取至 0.001 ms 的整段均值下界。“约”表示短筛日志仅保存四舍五入后的目标率。'
        '流水配置写为“查询槽数 × 每槽原始页读 QD”。“共享”表示总队深被分摊至各槽。'
        '门槛列按“本条 / 双条合计”排列，“?”表示单条判定未保留。',
    ]
    verdict = {True: '过', False: '未过', None: '?'}

    def number(value):
        return '—' if value is None else f'{value:.2f}'

    previous = None
    for i, r in enumerate(rows, start=1):
        if r['source'] != previous:
            lines.extend(['', '### ' + titles[r['source']], '',
                          '| 序号 | 阶段 | 槽 × QD | 种子 | 设定 QPS | 实际到达 QPS | 完成 QPS | 平均延迟 ms | 应用 MB/s | 门槛 |',
                          '|---:|---|---|---:|---:|---:|---:|---:|---:|---|'])
            previous = r['source']
        nominal = number(r['nominal_qps'])
        if r['nominal_qps_precision'] == 'rounded in stdout':
            nominal = f"约 {r['nominal_qps']:.0f}"
        latency = number(r['lat_ms'])
        if r['lower_bound_mean_ms'] is not None:
            latency = lower_bound(r['lower_bound_mean_ms'])
        slots = f"{r['workers']} × {r['raw_qd_per_slot']}"
        if r['qd_policy'] == 'shared':
            slots += ' 共享'
        cells = (i, phases[r['phase']], slots, r['seed'], nominal, number(r['realized_offered_qps']),
                 number(r['completed_qps']), latency, number(r['tier_MBps']),
                 f"{verdict[r['trial_pass']]} / {verdict[r['both_trials_pass']]}")
        lines.append('| ' + ' | '.join(map(str, cells)) + ' |')
    return '\n'.join(lines) + '\n'


def export():
    rows = trials()
    csv_path = FIG / 'nvme_30m_load_trials.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    extras = read(EXTRA)
    idx = {(e['workers'],e['rounded_rate']):i for i,e in enumerate(extras['screen'])}
    sets = [(GPU,'matched80',0,'同步 GPU，80 MB/s'), (CPU,'matched80',0,'同步 CPU，80 MB/s'),
            (PIPE,'matched80',0,'双槽流水，80 MB/s'), (CPU,'screen',4,'同步 CPU，短筛'),
            (CPU,'confirmation',0,'同步 CPU，独立复核'),
            (EXTRA,'screen',idx[2,60],'双槽流水，短筛'), (EXTRA,'screen',idx[2,75],'双槽流水，短筛'),
            (EXTRA,'screen',idx[8,105],'八槽流水，短筛'),
            (EXTRA,'confirmation',0,'八槽流水，共享 QD，复核'),
            (EXTRA,'confirmation',1,'双槽流水，每槽 QD，复核'),
            (EXTRA,'confirmation',2,'八槽流水，每槽 QD，复核'),
            (EXTRA,'confirmation',3,'双槽流水，共享 QD，复核')]
    lines = [table_pair(rows,*key) for key in sets]
    strong = [r for r in rows if r['source'] != OLD]
    cases = Counter(r['record_type'] for r in strong)
    full_confirmation = [r for r in strong if r['phase'] in ('confirmation','matched80')]
    passes = sum(r['both_trials_pass'] for r in full_confirmation)//2
    assert len(rows)%2 == 0
    matched = [r for r in strong if r['phase']=='matched80' and r['source']==GPU]
    src = lambda p: f'[{Path(p).name}](../../../../{p})'
    raw = read('build/strongnvme/30m.b1.service.json')
    exact_bytes, code_bytes = mean(raw['raw_bytes']), mean(raw['code_bytes'])
    block = f'''# LAION 30M 实体 NVMe 逐负载结果

GPU 先用 IVF–RaBitQ 得到固定的 256 个候选，再读完整向量返回 Top-10。1,024 条留出查询的 Recall@10 为 {100*read(GPU)['recall']:.4f}%，服务显存峰值 {read(GPU)['peak']:.3f} GiB。ZHITAI Ti600 1TB 的 {len(strong)//2} 组开放负载中，含独立复核与同带宽点 {len(full_confirmation)//2} 组，{passes} 组同时通过两条复核轨迹。同步 GPU 同带宽点仍完成 {mean(r['completed_qps'] for r in matched):.2f} QPS，平均 {mean(r['lat_ms'] for r in matched):.2f} ms。这里报告的是指定延迟目标下已验证的运行点。

[下载逐次实测 CSV](nvme_30m_load_trials.csv) 包含每个负载的两条轨迹。ZHITAI 共 {len(strong)} 行，其中完整记录 {cases['full']} 行、仅保留短筛日志的记录 {cases['rounded_summary_only']} 行、提前终止的延迟下界 {cases['terminated_lower_bound']} 行。另附旧版 Intel SSDPEKNU512GZ 的两条低负载轨迹，设备列单独注明。

| 实现与阶段 | 设定到达 QPS | 实际完成 QPS，两条 | 端到端均值 ms，两条 | 应用读取 MB/s，两条 | 双轨迹门槛 |
|---|---:|---:|---:|---:|---|
'''+'\n'.join(lines)+f'''

短筛使用种子 7017、25017，独立复核与同带宽使用 12933、84519。表内两数均按这个顺序。设定到达率是泊松过程参数，实际到达率另见 CSV。每条轨迹都要求全段与后半段均值 ≤10 ms，完成率 ≥ 实际到达率的 97.5%。同步实现另检查服务忙碌比 <1。复核按 8 秒生成到达轨迹并去除前 20% 请求，实际测量窗口随种子变化。短筛的通过只说明该组短轨迹过线。

- `rounded_summary_only` 对应补充筛选的原始日志，只保存四舍五入的设定到达率、两个均值与双轨迹判定。失败组的单条轨迹判定、完成 QPS 与带宽均留空。
- `terminated_lower_bound` 对应提前证实超时的轨迹。在停止点，将已到达但尚未发出的查询等待时间之和除以整条轨迹保留段的查询总数，得到最终平均延迟的下界。表内 ≥ 表示该下界。完成 QPS、最终均值与应用读取带宽留空。`device_read_MBps` 与 `process_read_MBps` 描述实际运行期间的整盘及进程流量。
- 在 105 QPS、八槽、共享队深复核中，整盘分别读取 {extras['confirmation'][0]['trials'][0]['device_read_MBps']:.1f}、{extras['confirmation'][0]['trials'][1]['device_read_MBps']:.1f} MB/s，两条延迟下界仍越线。后续八槽、每槽 QD128 复核的两段整盘读带宽降至 {extras['confirmation'][2]['trials'][0]['device_read_MBps']:.2f}、{extras['confirmation'][2]['trials'][1]['device_read_MBps']:.2f} MB/s，设备平均读等待 {extras['confirmation'][2]['trials'][0]['device_mean_read_await_ms']:.1f}、{extras['confirmation'][2]['trials'][1]['device_mean_read_await_ms']:.1f} ms。后者反映了共享系统盘当时的异常状态。[计数器原始记录](../../../../{EXTRA})
- `tier_MBps` 按实际完成请求的页字节除以端到端观察窗口时长计算，计入排队、计算与空闲。held-out batch=1 平均每查询读完整向量页 {exact_bytes:,.0f} B 和二级长码页 {code_bytes:,.0f} B。I/O 函数的活跃期带宽单列 `active_GBps`。带宽单位均为十进制。[分查询实际读字节](../../../../build/strongnvme/30m.b1.service.json)

记录分别来自同步 GPU {src(GPU)}、同步 CPU {src(CPU)}、流水主扫 {src(PIPE)}、补充筛选及独立复核 {src(EXTRA)}、旧版 Intel 对照 {src(OLD)}。生成入口为 [report_30m.py](../strongnvme/report_30m.py)。
'''
    (FIG / 'nvme_30m_load_trials.md').write_text(block + all_trial_tables(rows))
    print(len(rows),'trial records',cases,len(full_confirmation)//2,'confirmations including matched traffic')


if __name__ == '__main__':
    export()
