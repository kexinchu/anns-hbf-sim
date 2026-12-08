"""Remote CPU-only read-only aggregation; does not import the GPU/native service."""
import argparse,hashlib,json,socket,time
from pathlib import Path
assert socket.gethostname()=='kexin-server', 'Numerical analysis executes remotely only'
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('/home/kexin/native-anns-io-diagnosis-20261118'));ap.add_argument('--tag',default='reallocate_screen_v1');a=ap.parse_args()
source=a.root/(a.tag+'_summary.json');summary=json.loads(source.read_text());assert summary['complete'] and len(summary['results'])==36
rows=[];groups={}
for i,item in enumerate(summary['results']):
    path=a.root/item['tag']/'results.json';result=json.loads(path.read_text());assert result['complete'] and result['requests']==64
    manifest_path=path.with_name('manifest.json');manifest=json.loads(manifest_path.read_text());c=item['config'];u=result['window']['process_cpu'];io=result['io']
    assert c['backend']==4 and c['cache_mb']+c['inflight']==1056 and c['extent']==(256 if c['gap']==32 else 64)
    n=result['requests'];diag=result['native_diagnostics']
    r=dict(order=i,tag=item['tag'],repeat=int(item['tag'].rsplit('_r',1)[1]),depth=c['inflight'],active=c['active'],gap=c['gap'],extent=c['extent'],cache_mib=c['cache_mb'],qps=result['window_qps'],p99_ms=result['latency_ms']['p99'],mean_ms=result['latency_ms']['mean'],user_cpu_ms_per_query=u['user_s']*1000/n,system_cpu_ms_per_query=u['system_s']*1000/n,total_cpu_ms_per_query=(u['user_s']+u['system_s'])*1000/n,read_bytes=io['read_bytes'],read_bytes_per_query=io['read_bytes']/n,cache_hits=io['cache_hits'],page_requests=io['page_requests'],cache_hit_fraction=io['cache_hits']/io['page_requests'],extents=io['extents'],io_mean_ms=result['stages']['io']['mean_ms'],per_disk_sample_completion_proxy_ms={d:v['completion_proxy_ms'] for d,v in diag['per_disk'].items()},resources=manifest['io_resources'],results_sha256=sha(path),manifest_sha256=sha(manifest_path))
    rows.append(r);groups.setdefault((r['depth'],r['active'],r['gap']),[]).append(r)
assert len(groups)==18 and all(len(v)==2 and {r['repeat'] for r in v}=={0,1} for v in groups.values())
configs=[]
for key,rs in groups.items():
    rs.sort(key=lambda r:r['repeat']);d,active,gap=key
    controls=sorted(groups[(32,active,gap)],key=lambda r:r['repeat'])
    qps=[r['qps'] for r in rs]
    configs.append(dict(depth=d,active=active,gap=gap,extent=rs[0]['extent'],cache_mib=rs[0]['cache_mib'],runs=rs,harmonic_qps=2/sum(1/v for v in qps),minimum_qps=min(qps),maximum_qps=max(qps),repeat_ratio=max(qps)/min(qps),worst_p99_ms=max(r['p99_ms'] for r in rs),mean_cpu_ms_per_query=sum(r['total_cpu_ms_per_query'] for r in rs)/2,same_repeat_qps_ratio_to_depth32=[r['qps']/ctrl['qps'] for r,ctrl in zip(rs,controls)],repeat_qps_difference_above20pct=max(qps)/min(qps)>1.2))
ranked=sorted(configs,key=lambda r:(-r['minimum_qps'],-r['harmonic_qps']))
flags=[dict(depth=c['depth'],active=c['active'],gap=c['gap'],repeat_ratio=c['repeat_ratio'],reason='Repeat QPS differs by >20%; retain both and inspect timeline; not automatic proof of a device slow state.') for c in configs if c['repeat_qps_difference_above20pct']]
result=dict(complete=True,tag=a.tag,query_count=36*64,source_sha256=sha(source),script_sha256=sha(__file__),configs=configs,ranked_by_worse_repeat=[dict(depth=c['depth'],active=c['active'],gap=c['gap'],minimum_qps=c['minimum_qps'],harmonic_qps=c['harmonic_qps'],worst_p99_ms=c['worst_p99_ms']) for c in ranked],repeat_flags=flags,all_rows=rows,scope=['All 36 cases retained; no anomalous run dropped.','Ranks use worse of two short-run QPS values; this is only a confirmation shortlist, not steady-state capacity.','Per-query CPU uses full-process window user+system counters, not bounded native detail sampling.','Registered cache+buffer sub-budget equals1056MiB; other kernel and ring metadata remain separately scoped.','Correctness/resource certification and device-state diagnosis belong to independent timeline audit.','Higher completion-proxy latency can reflect higher depth; this script does not label it NAND latency or automatically classify it as a firmware slow state.'])
out=a.root/(a.tag+'_comparison.json');out.write_text(json.dumps(result,indent=2)+'\n')
text='# 读槽/缓存预算重分配：两轮完整筛选\n\n36个64-query cohort全部保留。下表为正序/反序；CPU为完整进程user+system累计CPU/query。数值单位：p99毫秒、CPU毫秒/query、读取量十进制MB/query；命中率分母为逻辑请求页。\n\n|depth/active/gap|QPS|p99 ms|CPU ms/q|读 MB/q|cache hit %|\n|---|---:|---:|---:|---:|---:|\n'
for c in sorted(configs,key=lambda r:(r['active'],r['depth'],r['gap'])):
    rs=c['runs'];pair=lambda k,scale=1:' / '.join(f'{r[k]*scale:.3f}' for r in rs)
    text+=f"|{c['depth']}/{c['active']}/{c['gap']}|{pair('qps')}|{pair('p99_ms')}|{pair('total_cpu_ms_per_query')}|{pair('read_bytes_per_query',1e-6)}|{pair('cache_hit_fraction',100)}|\n"
text+='\n按两轮中较低QPS排序的前三组（仅供选择确认，不是稳定容量判定）：\n\n'
for c in ranked[:3]:
    text+=f"- depth{c['depth']} / active{c['active']} / gap{c['gap']}：最低QPS {c['minimum_qps']:.3f}，两轮合并速率 {c['harmonic_qps']:.3f}，最差p99 {c['worst_p99_ms']:.3f}ms；对同active/gap的depth32各轮QPS比值为 {c['same_repeat_qps_ratio_to_depth32'][0]:.3f}/{c['same_repeat_qps_ratio_to_depth32'][1]:.3f}。\n"
text+='\n确认必须包含旧depth32/active4/gap8 anchor与所选active/gap的depth32控制，正反顺序。即使某个深度更快，也不能省略它在另一轮的异常或退化。若depth128还在增长，只能说明本次上限仍未饱和。gap32同时用256页extent，属于组合配置，不能把差异全部归为gap。\n'
text+='\n两轮差异超过20%的配置：'+(', '.join(f"d{x['depth']}/a{x['active']}/g{x['gap']}({x['repeat_ratio']:.3f}x)" for x in flags) if flags else '无。')+'\n'
text+='\n完整JSON保留每轮user/system CPU、actual read bytes、cache hit计数、原始文件hash及有界extent完成包络。这里没有独立验证全部输出/资源，也没有把更深队列下变长的完成包络自动判为设备慢态；正式审核和设备时间线由独立审核完成。\n'
(a.root/(a.tag+'_comparison.md')).write_text(text)
print(json.dumps(dict(complete=True,ranked=result['ranked_by_worse_repeat'],repeat_flags=flags,output=str(out)),indent=2))
