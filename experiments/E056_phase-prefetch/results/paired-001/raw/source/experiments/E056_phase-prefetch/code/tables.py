"""Generate the complete scoreboard and matched-control differences from main.csv."""
from common import *
d={a['name']:a for a in rows(E/'analysis/main.csv')}
def value(n,col):return float(d[n][col])
parts=[
('全速对照',['base','basex2']),
('只在精排时限速',['phase1600','phase1900','phase2000','phase2100','phase2400','phase3200','phase4800']),
('邻组水位和限速范围',['guard2400w50','guard2400w75','guard2400w100','guard3200w75','cross2400','cross3200','ahead2400']),
('等总预约时长的静态档',['matchphase2000','matchphase2400','matchguard2400w75']),
('附加费用敏感性',['phase2000x0','phase2000x3','phase2000x20','phase4800x3','guard2400w75x0','guard2400w75x7','guard2400w75x20','cross2400x3','ahead2400x3']),
('串行门铃逐组配对价',['basexphase','phase2000xpaired','basexguard','guard2400w75xpaired'])]
def markdown():
    txt=['# E056 全部配置','',
         '所有结果为同一组查询两遍合计。整遍墙钟用于汇总 QPS、有效带宽、HBF 供数时间并集。均值与经验 P99 单位为 ms。争用、等页、附加调度和相对基线节省均为 µs/批，节省为负表示变慢。预约列是每页平均预约间隔，单位为 ns。','',
         '名称数字是限速时每页预约间隔的 ps 数。guard 的 w 为下一组已 ACK 页数比例下限。cross 仅限跨批组，ahead 仅限领先至少两组。match 是按动态整遍平均预约间隔设定的静态对照。x 数字为每组附加 µs，默认 2，base 为无附加费的 E054。xpaired、basexphase 和 basexguard 按本机原始组差额计费。','']
    seen=[]
    for title,names in parts:
        txt+=['## '+title,'','| 配置 | 预约 ns | 争用 | 等页 | 附加调度 | 净省 | QPS | 有效 GB/s | 供数 % | 均值 | P99 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for n in names:
            if n not in d:continue
            seen.append(n)
            cols=['reserved_ns','loss_us','wait_us','fee_us','net_saved_us','qps','useful_GBs','any_pct','mean_ms','p99_ms']
            fmt=['.4f','.3f','.3f','.3f','+.3f',',.2f',',.3f','.3f','.4f','.4f']
            txt.append('| '+' | '.join([n]+[format(value(n,c),z) for c,z in zip(cols,fmt)])+' |')
        txt.append('')
    assert set(seen)==set(d)
    (E/'analysis/all.md').write_text('\n'.join(txt)+'\n')
def contrast():
    records=[]
    for n,base in [('phase2000','basex2'),('guard2400w75','basex2'),('guard2400w75','matchguard2400w75'),
                   ('phase2000xpaired','basexphase'),('guard2400w75xpaired','basexguard')]:
        if n not in d or base not in d:continue
        assert abs(value(n,'fee_us')-value(base,'fee_us'))<1e-6
        z=dict(case=n,control=base,total_fee_us=value(n,'fee_us'))
        for k in ['qps','cycle_us','loss_us','wait_us','mean_ms','p99_ms','useful_GBs','any_pct','rx_front_us','rx_score_us','rx_other_us','rx_wait_us']:
            z['delta_'+k]=value(n,k)-value(base,k)
        z['relative_pct']=100*(value(n,'qps')/value(base,'qps')-1)
        records.append(z)
    if records:save(E/'analysis/contrasts.csv',records)
if __name__=='__main__':markdown();contrast()
