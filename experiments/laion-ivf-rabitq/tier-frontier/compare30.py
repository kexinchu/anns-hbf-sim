"""Compare measured 30M GPU+HBF points. From the repo root use the project .venv."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / 'scale256' / 'stream30'))
import media

BUILD = REPO / 'build' / 'tier30'
IVF = REPO / 'build' / 'tier-frontier' / 'ivf'
OUT = HERE / 'figure'
TARGET = .95
N = 1024
B = 4
NAMES = {'ivf': 'IVF–RaBitQ fixed 256', 'graph': 'BANG / global ACE-CAGRA graph', 'spann': 'SPANN / GPU head graph'}
METRICS = ['recall', 'qps', 'pages_q', 'rounds', 'wait_ms', 'gpu_ms', 'mean_ms', 'p99_ms']


def read_csv(path):
    with path.open(newline='') as fd:
        return list(csv.DictReader(fd))


def write_csv(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='') as fd:
        writer = csv.DictWriter(fd, records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def ivf_audit(source=IVF):
    runs = read_csv(source / 'ivf.csv')
    truth = np.load(REPO/'build/laion-ivf/scale/data/30m.gt.npy')[256:256+N]
    audit = []
    for point in sorted(runs, key=lambda d: int(d['nprobe'])):
        if int(point['size_m']) != 30 or int(point['width']) != 256:
            continue
        p = int(point['nprobe'])
        assert int(point['n']) == N and int(point['batch']) == B
        assert int(point['duplicate_candidates']) == 0 and float(point['peak_gib']) <= 7
        with np.load(source / f'30m.p{p}.w256.n1024.npz') as f:
            repeat = int(f['repeat'])
            rows = N*repeat//B
            times = f['gpu_sw_ms']
            addresses = f['pages']
            offsets = f['offsets']
            counts = np.diff(offsets).reshape(times.shape)
            assert times.shape == (rows,3)
            assert np.all(counts[:,:2] > 0) and np.all(counts[:,2] == 0)
            needs = []
            candidates = f['candidates'].reshape(rows, B, 256)
            assert np.all(np.diff(np.sort(candidates, axis=-1), axis=-1) > 0)
            for i in range(rows):
                a,z,h = offsets[3*i:3*i+3]
                cold, raw = addresses[a:z], addresses[z:h]
                assert np.all(cold >= media.COLD)
                assert np.array_equal(np.unique(cold),cold)
                assert np.array_equal(np.unique(candidates[i]//4),raw)
                needs.append([cold,raw,None])
            trace = media.prepare(times,[[None]*3 for _ in needs],needs)
            # All batches are ready at t=0. With W=1, consecutive completions
            # give each batch's own service time without open-arrival queueing.
            replay = media.run(trace,np.zeros((rows,B)),np.arange(rows),1,
                               prefetch=False,trim=0,per_group=True)
            group = replay['groups']
            cold_wait, raw_wait = group['cold_stall_ms'], group['raw_stall_ms']
            assert np.array_equal(group['cold_demand_issued'],counts[:,0])
            assert np.array_equal(group['raw_demand_issued'],counts[:,1])
            service = np.diff(np.r_[0., replay['done_ms']])
            np.testing.assert_allclose(times.sum(1) + cold_wait + raw_wait,
                                       service, rtol=0, atol=1e-6)
            actual = f['answers']
            targets = np.tile(truth, (repeat,1))
            hits = (targets[:,:,None] == actual[:,None,:]).any(2)
            recalls = hits.reshape(repeat,N,10).mean(axis=(1,2))
            recall = hits.mean()
            metrics = dict(recall=recall, qps=N*repeat*1000/service.sum(),
                           pages_q=counts.sum()/(N*repeat), rounds=(counts>0).sum(1).mean(),
                           wait_ms=(cold_wait+raw_wait).mean(), gpu_ms=times.sum(1).mean(),
                           mean_ms=service.mean(), p99_ms=np.percentile(service,99))
            columns = {'qps':'qps','recall':'recall','pages_q':'pages_per_query',
                       'wait_ms':'device_wait_ms','gpu_ms':'gpu_sw_ms','mean_ms':'mean_ms',
                       'p99_ms':'p99_ms'}
            for out, original in columns.items():
                np.testing.assert_allclose(metrics[out],float(point[original]),rtol=1e-5,atol=1e-6)
            rep_qps = N*1000/service.reshape(repeat,-1).sum(1)
            averages = times.mean(0)
            audit.append(dict(size=30,setting=f'nprobe={p}',**metrics,
                              n=N,batch=B,repeat=repeat,peak_gib=point['peak_gib'],
                              recall_min=recalls.min(),recall_max=recalls.max(),
                              qps_min=rep_qps.min(),qps_max=rep_qps.max(),
                              cold_pages_q=counts[:,0].mean()/B,raw_pages_q=counts[:,1].mean()/B,
                              cold_wait_ms=cold_wait.mean(),raw_wait_ms=raw_wait.mean(),
                              gpu_before_cold_ms=averages[0],gpu_between_reads_ms=averages[1],
                              gpu_after_raw_ms=averages[2]))
    assert audit
    return audit


def audit_spann(points,trace_dir=None):
    from spann30_media import demand_ms
    root = BUILD/'spann'
    trace_dir = trace_dir or root
    truth = np.load(REPO/'build/laion-ivf/scale/data/30m.gt.npy')[256:256+N]
    directory = np.load(root/'directory.npz')['offsets']
    for point in points:
        width = int(point['setting'].split('=')[-1])
        repeat = int(point['repeat'])
        with np.load(trace_dir/f'p{width}.npz') as z:
            rows = z['data']
            answers = z['answers'].reshape(repeat,N,10)
            assert np.all(np.diff(np.sort(answers,axis=2),axis=2)>0)
            hits = (answers[:,:,:,None]==truth[None,:,None,:]).any(2).sum(2)
            np.testing.assert_array_equal(rows[:,0],np.repeat(np.arange(repeat),N//B))
            np.testing.assert_array_equal(rows[:,1],np.tile(np.arange(0,N,B),repeat))
            np.testing.assert_array_equal(rows[:,2],hits.reshape(-1,B).sum(1))
            recall = hits.mean(1)/10
            np.testing.assert_allclose(recall.mean(),float(point['recall']),rtol=1e-9)
            service = rows[:,3:6].sum(1)
            speeds = N*1000/service.reshape(repeat,-1).sum(1)
            np.testing.assert_allclose(N*repeat*1000/service.sum(),float(point['qps']),rtol=1e-9)
            point.update(recall_min=recall.min(),recall_max=recall.max(),
                         qps_min=speeds.min(),qps_max=speeds.max())
            releases = z['offsets']
            lists = z['page_lists']
            for i,(lo,hi) in enumerate(zip(releases,releases[1:])):
                ids = lists[lo:hi]
                assert np.all(np.diff(ids)>0)
                starts,ends = directory[ids],directory[ids+1]
                assert rows[i,6] == (ends-starts).sum()
                assert rows[i,7] == int(np.any(starts<ends))
            # The independent original controller has also been compared at
            # >QD on actual posting ranges. Spot-check per-point archived waits.
            for i in np.linspace(0,len(rows)-1,6,dtype=int):
                ids = lists[releases[i]:releases[i+1]]
                np.testing.assert_allclose(demand_ms(directory[ids],directory[ids+1]),
                                           rows[i,5],atol=.25/media.TICKS_MS,rtol=0)
    return points


def normalize(kind, data):
    result = []
    for d in data:
        for k,expected in [('size',30),('size_m',30),('n',N),('queries',N),('batch',B),('windows',1),('inflight_batches',1)]:
            if k in d and d[k] != '':
                assert int(d[k]) == expected, (kind, d['setting'], k, d[k])
        if d.get('peak_gib'):
            assert 0 < float(d['peak_gib']) <= 7, (kind, d['setting'], d['peak_gib'])
        if d.get('observed_gpu_used_bytes'):
            assert int(d['observed_gpu_used_bytes']) <= 7*(1<<30)
        fields = {key:float(d[key]) for key in METRICS}
        assert all(np.isfinite(x) for x in fields.values())
        assert 0 <= fields['recall'] <= 1 and fields['pages_q']>0 and fields['rounds']>0
        assert fields['wait_ms']>=0 and fields['gpu_ms']>=0 and fields['p99_ms']>0
        assert abs(fields['gpu_ms']+fields['wait_ms']-fields['mean_ms'])<.002
        assert np.isclose(fields['qps']*fields['mean_ms'], B*1000, rtol=.0001)
        variant = d.get('variant','')
        if kind == 'graph' and d.get('pq_bytes'):
            variant = f"PQ {int(d['pq_bytes'])} B"
        r_min = d.get('recall_min','')
        r_max = d.get('recall_max','')
        result.append(dict(method=NAMES[kind],variant=variant,
                           size=30,setting=d['setting'],**fields,
                           new_page_rounds=float(d.get('cold_rounds',fields['rounds'])),
                           repeat=int(d.get('repeat',1)),recall_min=r_min,recall_max=r_max,
                           qps_min=d.get('qps_min',''),qps_max=d.get('qps_max',''),
                           hbf_gbs=fields['pages_q']*4096*fields['qps']/1e9))
    assert len({(r['setting'],r['variant']) for r in result}) == len(result)
    return result


def matched(points,target=TARGET):
    summary = []
    for name in NAMES.values():
        candidates = [p for p in points if p['method']==name]
        assert candidates
        passing = [p for p in candidates if p['recall'] >= target]
        if passing:
            selected = max(passing, key=lambda p:p['qps'])
        else:
            selected = max(candidates,key=lambda p:(p['recall'],p['qps']))
        summary.append(dict(target_recall=target,meets_target=bool(passing),**selected))
    return summary


def write_summary(best,at_reference,points,anchor,spann_disk,paired_point,staged_single):
    lines = [
        '# LAION 30M 在 Recall@10 ≥ 95% 时的端到端性能', '',
        '单 GPU，7 GiB 显存预算，每批 4 条查询，一个批次在途。用相同的 1,024 条查询与 30M 全库精确 Top-10 计算召回。表中每种方法选择合并两遍结果后达标、实测 QPS 最高的设置。', '',
        '| 方法 | 设置 | 达标 | Recall@10 | QPS | 页/查询 | 依赖轮/批 | 有新页轮/批 | HBF 等待 ms/批 | GPU 与控制 ms/批 | 平均 ms | P99 ms |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d in best:
        values = [d['method'],d['setting'],'是' if d['meets_target'] else '否',
                  f"{100*d['recall']:.3f}%",f"{d['qps']:,.1f}",f"{d['pages_q']:.2f}",
                  f"{d['rounds']:.2f}",f"{d['new_page_rounds']:.2f}",f"{d['wait_ms']:.4f}",
                  f"{d['gpu_ms']:.4f}",f"{d['mean_ms']:.4f}",f"{d['p99_ms']:.4f}"]
        lines.append('| '+' | '.join(values)+' |')
    lines += ['', '每查询页数等于批内实际返回的 4 KiB 页数除以 4。依赖轮数按整批计算。图搜索中，部分非空扩展轮只命中已取回的页，另一个轮数列只计产生新物理页的轮次。HBF 等待为暴露在端到端关键路径上的时间。平均值和 P99 使用批服务时间，QPS 等于 4,000 除以平均批服务毫秒数。', '']
    for d in best:
        if d['meets_target'] and d['recall_min']!='' and float(d['recall_min'])<TARGET:
            qualified = [r for r in points if r['method']==d['method'] and r['recall_min']!=''
                         and float(r['recall_min'])>=TARGET]
            lines += [f"{d['method']} 的 {d['setting']} 在各次重复中的 Recall@10 范围为 {float(d['recall_min']):.4%} 至 {float(d['recall_max']):.4%}。"]
            if qualified:
                robust = max(qualified,key=lambda r:r['qps'])
                lines.append(f"若要求每次重复都过线，最快设置为 {robust['setting']}，实测 {robust['qps']:,.1f} QPS，合并 Recall@10 为 {robust['recall']:.4%}。")
            lines.append('')
    threshold = at_reference[0]['target_recall']
    summary = '，'.join(f"{r['method']} 的 {r['setting']} 为 {r['qps']:,.1f} QPS（召回 {r['recall']:.3%}）" for r in at_reference if r['meets_target'])
    lines += [f"把共同门槛进一步提高到 IVF 过线点的实际召回 {threshold:.4%} 后，{summary}。[同门槛的全部指标](30m-at-ivf-recall.csv)", '']
    if anchor is not None:
        lines += [f"同一会话另外复跑了 IVF 固定 Top-256 的 nprobe=350。Recall@10 为 {anchor['recall']:.3%}，吞吐为 {anchor['qps']:,.1f} QPS，每批平均 {anchor['mean_ms']:.4f} ms，HBF 等待 {anchor['wait_ms']:.4f} ms。图中星号对应这次复核。[两次 IVF 的阶段计时](30m-ivf-sensitivity.csv)", '']
    if paired_point is not None:
        lines += [f"主表的 SPANN 在预备好真实载荷后，按单一设置连续处理不同查询批。对于 lists=34，同一批上交错运行多个检索设置的对照取得 {paired_point['qps']:,.1f} QPS，Recall@10 为 {paired_point['recall']:.3%}。[交错设置的曲线](30m-recall-qps-paired.png)", '']
    if spann_disk is not None:
        lines += [f"另外用文件逐批供给单一 SPANN 设置 {spann_disk['setting']}，实测 Recall@10 {spann_disk['recall']:.3%}，{spann_disk['qps']:,.1f} QPS，P99 {spann_disk['p99_ms']:.3f} ms。不同计时协议保留为独立观测。[SPANN 单设置复核](30m-spann-sensitivity.csv)", '']
    if staged_single is not None:
        lines += [f"在独立进程里用同样的预备载荷、只运行 {staged_single['setting']}，SPANN 为 {staged_single['qps']:,.1f} QPS，Recall@10 为 {staged_single['recall']:.3%}，平均 {staged_single['mean_ms']:.4f} ms。[同一设置的计时对照](30m-spann-sensitivity.csv)", '']
    if paired_point is not None:
        lines += ['SPANN 在 95% 附近的 QPS 随列表数有上下波动。上述选择只据本次实测。CSV 中可查看每个设置的两遍 QPS 和召回范围。','']
    lines += ['[完整测点](30m-recall-qps.csv) · [95% 表的 CSV](30m-at95.csv) · [IVF 逐阶段复核](30m-ivf-stage-audit.csv)', '']
    (OUT/'30m-at95.md').write_text('\n'.join(lines))


def render(points,threshold_rows,anchor=None,spann_disk=None,paired_point=None,filename="30m-recall-qps.png"):
    import importlib.util
    if importlib.util.find_spec('matplotlib') is None:
        sys.path.append(str(REPO/'build/tier-frontier/plot-lib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    zoom = len(points)>25
    fig, panels = plt.subplots(1,2 if zoom else 1,squeeze=False,
                               figsize=(12.5 if zoom else 8.4,5.3),layout='constrained')
    axes = panels[0]
    colors = ['#343e62','#007a91','#a75614']
    markers = ['o','D','s']
    for name,color,marker in zip(NAMES.values(),colors,markers):
        groups = sorted({x['variant'] for x in points if x['method']==name})
        for group_no,variant in enumerate(groups):
            rows = [x for x in points if x['method']==name and x['variant']==variant]
            records = sorted(rows,key=lambda x:(x['recall'],x['qps']),reverse=True)
            label = f'{name} · {variant}' if variant else name
            hollow = group_no % 2 == 1
            frontier = []
            best = -np.inf
            for r in records:
                if r['qps']>best:
                    frontier.append(r)
                    best=r['qps']
            for ax in axes:
                ax.scatter([x['recall']*100 for x in rows],[x['qps'] for x in rows],
                           label=label,facecolors='none' if hollow else color,edgecolors=color,
                           marker=marker,s=35,zorder=3)
                ax.plot([r['recall']*100 for r in frontier],[r['qps'] for r in frontier],
                        c=color,lw=1.25,ls='--' if hollow else '-',alpha=.85)
    selected = [r for r in threshold_rows if r['meets_target']]
    for ax in axes:
        ax.scatter([r['recall']*100 for r in selected],[r['qps'] for r in selected],
                   s=105,facecolors='none',edgecolors='#202124',lw=1.1,
                   label='Fastest tested at ≥95%',zorder=4)
        if anchor is not None:
            ax.scatter([anchor['recall']*100],[anchor['qps']],marker='*',s=95,
                       c='#b14a75',edgecolors='white',linewidth=.5,zorder=5,
                       label='IVF current-session repeat')
        if paired_point is not None:
            ax.scatter([paired_point['recall']*100],[paired_point['qps']],marker='^',s=64,
                       facecolors='white',edgecolors='#a75614',linewidth=1.3,zorder=5,
                       label='SPANN 34 lists, mixed settings')
        if spann_disk is not None:
            ax.scatter([spann_disk['recall']*100],[spann_disk['qps']],marker='P',s=64,
                       c='#7c4ca3',edgecolors='white',linewidth=.6,zorder=5,
                       label='SPANN single setting, file fixture')
        ax.axvline(95,ls='--',lw=1,color='#888',zorder=1)
        ax.set(xlabel='Recall@10 (%)',yscale='log')
        ax.grid(which='major',alpha=.23)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Queries / second')
    if zoom:
        axes[0].set_title('Full measured range')
        axes[1].set(title='Near the 95% target',xlim=(93,97),xticks=[93,94,95,96,97])
        local=[r['qps'] for r in points if .93<=r['recall']<=.97]
        if local:
            axes[1].set_ylim(min(local)*.84,max(local)*1.22)
    for ax in axes:
        lo,hi=ax.get_ylim()
        ticks=[d*10**e for e in range(-2,6) for d in (1,2,3,5) if lo<=d*10**e<=hi]
        if len(ticks)>=2:
            ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.0f}' if v>=1 else f'{v:.1f}'))
        ax.yaxis.set_minor_formatter(NullFormatter())
    fig.suptitle('LAION 30M  ·  GPU + modeled HBF')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',
               frameon=False,fontsize=9,ncols=3)
    fig.savefig(OUT/filename,dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--anchor-only',action='store_true')
    opt = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    audited = ivf_audit()
    write_csv(BUILD/'ivf/frontier.csv',audited)
    write_csv(OUT/'30m-ivf-stage-audit.csv',audited)
    anchor_point = None
    anchor_path = BUILD/'ivf-sensitivity'
    if (anchor_path/'ivf.csv').exists() or opt.anchor_only:
        anchor = ivf_audit(anchor_path)
        reference = next(row for row in audited if row['setting']=='nprobe=350')
        assert len(anchor)==1 and anchor[0]['setting']==reference['setting']
        anchor_point = anchor[0]
        sensitivity = [dict(run=label,**r) for label,r in [('reference',reference),('current',anchor[0])]]
        write_csv(OUT/'30m-ivf-sensitivity.csv',sensitivity)
    if opt.anchor_only:
        return
    if opt.audit_only:
        return
    base = normalize('ivf',audited) + normalize('graph',read_csv(BUILD/'graph/frontier.csv'))
    def spann_source(directory,variant):
        rows = audit_spann(read_csv(directory/'frontier.csv'),directory)
        for r in rows:
            r['variant'] = variant
        return normalize('spann',rows)
    paired = spann_source(BUILD/'spann','mixed settings')
    staged_path = BUILD/'spann/staged'
    staged = (spann_source(staged_path,'serial, prestaged payloads')
              if (staged_path/'frontier.csv').exists() else [])
    points = base + (staged or paired)
    disk_root = BUILD/'spann/isolated-p34'
    spann_disk = None
    if (disk_root/'frontier.csv').exists():
        measurements = spann_source(disk_root,'single setting, file fixture')
        assert len(measurements)==1
        spann_disk = measurements[0]
    mixed34 = next(r for r in paired if r['setting']=='lists=34')
    primary34 = next((r for r in staged if r['setting']=='lists=34'),None)
    isolated_path = BUILD/'spann/staged-only34'
    staged_single = None
    if (isolated_path/'frontier.csv').exists():
        measurements = spann_source(isolated_path,'single setting, prestaged payloads')
        assert len(measurements)==1 and measurements[0]['setting']=='lists=34'
        staged_single=measurements[0]
    sensitivities = [r for r in [primary34,staged_single,mixed34,spann_disk] if r is not None]
    write_csv(OUT/'30m-spann-sensitivity.csv',sensitivities)
    archive = base + paired
    write_csv(OUT/'30m-recall-qps-paired.csv',archive)
    render(archive,matched(archive),anchor_point,spann_disk,filename='30m-recall-qps-paired.png')
    paired_point = mixed34 if staged else None
    write_csv(OUT/'30m-recall-qps.csv',points)
    best = matched(points)
    write_csv(OUT/'30m-at95.csv',best)
    reference_recall = next(r['recall'] for r in best if r['method']==NAMES['ivf'])
    at_reference = matched(points,reference_recall)
    write_csv(OUT/'30m-at-ivf-recall.csv',at_reference)
    write_summary(best,at_reference,points,anchor_point,spann_disk,paired_point,staged_single)
    render(points,best,anchor_point,spann_disk,paired_point)


if __name__=='__main__':
    main()
