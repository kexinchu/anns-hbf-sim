import socket,json,csv,sys,multiprocessing as MP
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'hbf-gemm-sense-2026-11-23'));from model import Bank,schedule

def io_worker(batch):
 B,start,groups=batch;chunks=[]
 for j,g in enumerate(groups):
  pp=np.fromfile(P/f'traces/pages_B{B}_{start}_g{j}.bin',dtype='u4')
  assert len(pp)==g['pages']
  for off in range(0,len(pp),65536):chunks.append((0,pp[off:off+65536],0.))
 bank=Bank(512,12.,3e12);_,io=schedule(bank,chunks,0.,[0.],0.);stats=bank.stats();bank.close()
 assert sum(len(x[1]) for x in chunks)==int(stats[0])==int(stats[1]);assert stats[2]==0
 return dict(B=B,start=start,io_service_ms=io,senses=int(stats[1]))

if __name__=='__main__':
 assert json.loads((P/'complete.json').read_text())['complete'];assert json.loads((P/'audit.json').read_text())['passed']
 rows=json.loads((P/'gpu_rows.json').read_text());first=[r for r in rows if r['rep']==0];assert len(rows)==381 and len(first)==127
 assert all(r['service_without_feed_ms']>=r['gpu_compute_ms'] for r in rows)
 for B in [64,128,256,512,1024,2048,4096]:assert np.mean([r['recall'] for r in rows if r['B']==B])>=0.9937255859375
 with MP.Pool(6) as pool:io=pool.map(io_worker,[(r['B'],r['start'],r['groups']) for r in first])
 (P/'hbf_io_model.json').write_text(json.dumps(io));lookup={(r['B'],r['start']):r for r in io}
 d=np.load(P/'index.npz');S=d['sizes'];O=d['offsets'];ids=d['ids'];S10=np.array([np.count_nonzero(ids[o:o+n]<10000000) for o,n in zip(O,S)],dtype='i8');O10=np.r_[0,np.cumsum(S10)[:-1]];assert S10.sum()==10000000
 traces=[]
 for r in first:
  route=np.load(P/f"traces/routes_B{r['B']}_{r['start']}.npy");ls=np.unique(route);mask=np.zeros(1953125,bool);intervals=[]
  for l in ls:
   lo=int(O10[l])*800//4096;hi=(int(O10[l]+S10[l])*800+4095)//4096;mask[lo:hi]=True
   intervals.append((int(O[l])*800//4096,(int(O[l]+S[l])*800+4095)//4096))
  last=-1;count=0
  for lo,hi in sorted(intervals):count+=max(0,hi-max(lo,last));last=max(last,hi)
  assert count==r['cold_pages']==lookup[r['B'],r['start']]['senses']
  traces.append(dict(B=r['B'],start=r['start'],visited_lists=len(ls),cold_pages25M=count,matched_prefix10M_pages=int(mask.sum()),optimistic_8GiB_cache_miss_lower_bound=max(0,count-8*1024**3//4096)))
 ODIR=P/'results';ODIR.mkdir(exist_ok=True);summary=[]
 for B in [64,128,256,512,1024,2048,4096]:
  rr=[r for r in rows if r['B']==B];tt=[r for r in traces if r['B']==B];ii=[r for r in io if r['B']==B]
  x=dict(B=B,**{k:float(np.mean([r[k] for r in rr])) for k in ['gpu_compute_ms','service_without_feed_ms','gemm_ms','topk_ms','merge_ms','route_ms','group_ms','query_pack_ms','prepare_wall_ms','raw_and_id_h2d_ms','cpu_raw_pack_ms','wall_ms','recall','raw_bytes']},**{k:float(np.mean([r[k] for r in tt])) for k in ['visited_lists','cold_pages25M','matched_prefix10M_pages','optimistic_8GiB_cache_miss_lower_bound']},hbf_service_model_ms=float(np.mean([r['io_service_ms'] for r in ii])))
  x['core_effective_tflops']=sum(r['useful_flops'] for r in rr)/sum(r['gpu_compute_ms'] for r in rr)/1e9;x['service_without_feed_effective_tflops']=sum(r['useful_flops'] for r in rr)/sum(r['service_without_feed_ms'] for r in rr)/1e9;x['cold_GB']=x['cold_pages25M']*4096/1e9;summary.append(x)
 for name,data in [('summary',summary),('page_trace',traces)]:
  (ODIR/f'{name}.json').write_text(json.dumps(data,indent=2))
  with (ODIR/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots(1,3,figsize=(16,4.7),constrained_layout=True);bs=[r['B'] for r in summary]
 ax[0].plot(bs,[r['matched_prefix10M_pages']*4096/1e9 for r in summary],'o-',label='Matched official first10M (trace only)');ax[0].plot(bs,[r['cold_GB'] for r in summary],'s-',label='Official first25M (trace)');ax[0].set_ylabel('Distinct page demand GB / batch')
 for k,label in [('gpu_compute_ms','GPU core operators (measured)'),('service_without_feed_ms','Service excluding CPU feed (measured)'),('hbf_service_model_ms','512 banks / 12us / 3TB/s (modeled)')]:ax[1].plot(bs,[r[k] for r in summary],'o-',label=label)
 ax[1].set_ylabel('ms / batch; raw-data wait excluded from GPU')
 for k,label in [('wall_ms','CPU-fed endpoint (measured)'),('cpu_raw_pack_ms','CPU raw packing (measured)'),('raw_and_id_h2d_ms','PCIe raw + ID H2D (measured)')]:ax[2].plot(bs,[r[k] for r in summary],'o-',label=label)
 ax[2].set_ylabel('ms / batch; PCIe is not HBF')
 for a in ax:a.set_xscale('log',base=2);a.set_xticks(bs,labels=bs,rotation=45);a.set_xlabel('Batch size');a.grid(alpha=.25);a.legend(fontsize=7)
 fig.suptitle('25M CPU-resident FP32 vectors / fixed grouped GEMM + cuVS top-k / A6000');fig.savefig(ODIR/'comparison.png',dpi=160)
 lines=['# 25M CPU驻留：固定GEMM＋cuVS计算路径','',
 '数据为官方T2I1B连续前25M、D200 FP32，共20GB；没有复制10M扩容，也没有把查询放入库。原本地base.10M与官方前缀的字节/行顺序不一致，未验证两者向量集合是否相同，因此不把旧10M计时当作严格前缀扩容对照。额外按同一25M的前10M生成页轨迹控制，用于隔离规模对页饱和的影响，未把它称为GPU计时对照。',
 '数据来源：[BigANN官方数据定义](https://github.com/harsha-simhadri/big-ann-benchmarks/blob/main/benchmark/datasets.py)，下载 https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.1B.fbin 的字节8至20000000007。',
 '保留原IVF4096 centroids、4096条查询、nprobe256、k10、FP32/禁用TF32、CUTLASS cfg1 CTA64x128/carveout50、cuVS distributed32 whole-list top-k与最终merge。25M成员关系重新分配；ground truth是对25M的独立FP32穷举，不复用10M/1B ground truth。原内核二进制hash未变。','',
 '原向量常驻远程CPU内存；GPU只有两个3GiB容量受限的原向量槽，合计6GiB，满足8GiB原向量与32GiB总预算。组边界按容量切分，未更换GEMM tile或选择器。每批从CPU重新供数，不假设跨批持久GPU缓存。','',
 '## 计时口径','',
 '- GPU核心算子时间：数据到齐并同步后，CUDA event分别测路由、查询分组/打包、GEMM、局部top-k和最终merge之和。明确不含CPU准备原向量、PCIe传输或等待这些数据。这个口径不包括所有prefix/分配/元数据操作，不能冒称完整GPU端点。',
 '- 无供数服务时间：实际CPU查询到CPU结果wall time，扣除CPU原向量打包wall和原向量/ID传输wall；保留路由、调度、元数据、分配和选择开销。它与仅算GEMM或核心算子TFLOP/s不同。',
 '- CPU供数端到端：保留完整wall time，不扣任何打包/传输/等待。实际采用逐组供数并串行计算，双槽未启用异步供数重叠。PCIe供数不是HBF。','',
 '|B|GEMM ms|局部top-k ms|GPU核心算子 ms|无供数服务 ms|核心有效TFLOP/s|无供数服务有效TFLOP/s|',
 '|---:|---:|---:|---:|---:|---:|---:|']
 for r in summary:lines.append(f"|{r['B']}|{r['gemm_ms']:.3f}|{r['topk_ms']:.3f}|{r['gpu_compute_ms']:.3f}|{r['service_without_feed_ms']:.3f}|{r['core_effective_tflops']:.3f}|{r['service_without_feed_effective_tflops']:.3f}|")
 lines+=['','|B|CPU原向量打包 ms|原向量/ID H2D ms|CPU供数端到端 ms|recall@10|','|---:|---:|---:|---:|---:|']
 for r in summary:lines.append(f"|{r['B']}|{r['cpu_raw_pack_ms']:.3f}|{r['raw_and_id_h2d_ms']:.3f}|{r['wall_ms']:.3f}|{r['recall']:.6f}|")
 lines+=['','## 实际路由的页需求与HBF模型','',
 '|B|访问list数|同源前10M页数|25M页数|25M冷页GB|HBF服务模型ms|','|---:|---:|---:|---:|---:|---:|']
 for r in summary:lines.append(f"|{r['B']}|{r['visited_lists']:.1f}|{r['matched_prefix10M_pages']:.0f}|{r['cold_pages25M']:.0f}|{r['cold_GB']:.3f}|{r['hbf_service_model_ms']:.3f}|")
 lines+=['','页数由真实查询路由/扩展后的list布局逐页去重得到，4KiB边界跨vector/list均处理；独立区间并集核验。它是HBF页需求轨迹，不是物理HBF硬件计数。CPU实际传输按连续vector打包，不必与4KiB物理读字节相等。','',
 'HBF服务沿用512bank、12μs sense、16channel、3TB/s、严格bank前页完成后再sense、双bank缓存及两个256MiB提交窗口；按实际页ID逐事件回放sense与排队，冷页各sense一次。这些是模型参数，不是实测器件规格。只报告独立HBF读取服务时间，没有把CPU PCIewall time当作HBF端到端，也没有把max(读取,计算)冒充完整流水线。CPU压紧布局在真实HBF接入时还需GPU重排/拷贝，其成本未在本轮HBF服务模型中包含。','',
 '即使乐观允许整个8GiB都用于理想GPU缓存，每批新增页仍至少为max(0,本批所需页−2097152)；这个下界没有给缓冲预留空间，也不是本实现的缓存实测。逐批下界见page_trace.csv。实际默认CPU供数策略没有跨批原向量缓存。','',
 '25M的20GB原向量无法全驻留于8GiB，但固定4096list/nprobe256仍会使跨查询list覆盖迅速饱和。当前保留的强路径对被探测list的原向量进行GEMM扫描，不是只读取PQ筛选后少量候选。因此不能仅凭扩容期待冷页随batch线性增长。','',
 '## 核验与原始材料','',
 '128条真实数据子集的流式结果与独立CPU IVF完全匹配；25M完整测试中所有batch/重复的top10集合与首批参考一致，并单独对25M穷举GT计算recall。每B覆盖同4096条查询，共3轮/381批计时。GPU进程每0.5秒采样，最终审计通过后才生成报告。CPU数据打包和传输均是真实执行。',
 '全部数值实验、模型和绘图在cloudsys02的A6000远程服务器执行。目录 /home/kec23008/hbf-gemm-25m-2026-11-23/ 保存脚本、原始计时、路由、页ID、答案、进程监控与数据/内核manifest。']
 (ODIR/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary),flush=True);print('ANALYSIS COMPLETE',flush=True)
