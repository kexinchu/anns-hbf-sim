"""Publish all valid points, including performance regressions and sensitivity arms."""
from common import *
d=rows(E/'analysis/main.csv')
def key(a):
    return (a['mode']!='fixed',int(a['lead']),a['mode'],int(a['low']),int(a['high']),int(a['fee_ns']))
def value(a,k):return float(a[k])
def best(data):return max(data,key=lambda a:value(a,'qps'))
def main():
    lines=['# E062　完整结果','','L 为固定在途组上限。P 为评分阶段上限。W 在后继组未齐时放宽。A 和 B 在后继已齐的前提下，上一组实际回写重叠至少达到 50% 和 80% 才收紧。后缀 s 为每组附加反馈 ns，动态默认 50 ns。主价、取消控制保底的校准价、仅分摊和只加控制保底分别比较。','',
           'QPS 为两遍总查询数除以总墙钟。带宽用十进制 GB/s。供数是 HBF 实际传输时间并集占比。容量列是峰值同时占用的整槽 GiB。均值、经验 P99 单位为 ms，其余时长是每批 µs。评分包含空载和争用两项。反馈是本轮新增的窗口决策费。','']
    top=[]
    for tag,title in [('orig','原 K4/L3'),('cal','K64　校准与控制保底'),('zero','K64　校准，去掉控制保底'),('nom','K64　仅分摊原价'),('flat','K64　原价加 2 µs / 新增组')]:
        z=sorted((a for a in d if a['price']==tag),key=key)
        if not z:continue
        lines+=['## '+title,'','| 配置 | 峰值 GiB | 等页 | 回写重叠 | 争用 | 评分 | 反馈 | QPS | 有效 GB/s | 供数 % | 均值 | P99 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for a in z:
            ks=['peak_GiB','wait_us','rx_score_us','loss_us','score_us','fee_us','qps','useful_GBs','any_pct','mean_ms','p99_ms']
            fmt=['.4f','.3f','.3f','.3f','.3f','.3f',',.2f',',.2f','.3f','.3f','.3f']
            lines.append('| '+' | '.join([a['name']]+[format(value(a,k),f) for k,f in zip(ks,fmt)])+' |')
        lines.append('')
        fixed=[x for x in z if x['mode']=='fixed']
        dynamic=[x for x in z if x['mode']!='fixed' and int(x['fee_ns'])==50]
        if fixed and dynamic:
            u,v=best(fixed),best(dynamic)
            row=dict(price=tag,fixed=u['name'],dynamic=v['name'])
            for col in ['qps','loss_us','rx_score_us','score_us','wait_us','fee_us','cycle_us','useful_GBs','any_pct','rx_front_us','rx_control_us','rx_wait_us','mean_ms','p99_ms']:
                row['delta_'+col]=value(v,col)-value(u,col)
            row['relative_pct']=100*(value(v,'qps')/value(u,'qps')-1)
            top.append(row)
    (E/'analysis/all.md').write_text('\n'.join(lines)+'\n')
    if top:save(E/'analysis/contrasts.csv',top)
if __name__=='__main__':main()
