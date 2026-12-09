from pathlib import Path
import json,statistics as s
P=Path(__file__).resolve().parent
rows=[];text=['# 常规 CTA 分层归约补充对照','','score_fast.cu使用每warp局部归约、shared保存4个部分和、首warp再归约。FP32运算顺序改变；13个形状过FP64误差界，8个真实query/method案例的答案、每轮父节点/读页/准入路径仍与原参考相同，80次计时无路径变化。不是所有query的逐bit等价证明。','','在相同单query资源预算下，再补16个事件回放；只替换评分S成本，合并/控制成本固定为主实验原表。执行与原32case串行衔接，全程最多4CPUworker。','','|方法|warp coupled μs|常规CTA coupled μs|warp split μs|常规CTA split μs|','|---|---:|---:|---:|---:|']
for m in ['A','Ac','B','C']:
 vals={}
 for k in ['warp','ctafast']:
  for sp in [0,1]:
   cases=[json.loads((P/'events'/f'{m}_q{q}_{k}_split{sp}'/'PASS.json').read_text()) for q in range(2)];lat=s.mean(c['query']['response_ps']/1e6 for c in cases);adv=[]
   for q,c in enumerate(cases):
    base=json.loads((P/'events'/f'{m}_q{q}_warp_split0'/'PASS.json').read_text());adv += [(v-c['first_request_ps'][e])/1e6 for e,v in base['first_request_ps'].items() if int(e)>0]
   vals[(k,sp)]=lat;rows.append(dict(mode=m,kernel=k,split=sp,mean_latency_us=lat,mean_next_request_advance_us=s.mean(adv),min_next_request_advance_us=min(adv),max_next_request_advance_us=max(adv)))
 text.append('|'+m+'|'+'|'.join(f'{vals[k,sp]:.2f}' for k,sp in [('warp',0),('ctafast',0),('warp',1),('ctafast',1)])+'|')
text += ['','## 同一次补测中的实测 resident query wall time','','每种kernel每方法2queries×5重复，中位数；均包含host控制器、同步和评分回传，仍是resident backing，不能当HBF实测。','','|方法|warp ms|常规CTA ms|变化|','|---|---:|---:|---:|']
r=json.loads((P/'fast_cta/resident_results.json').read_text())['results']
for m in ['A','Ac','B','C']:
 a=s.median(v['wall_us'] for v in r if v['mode']==m and v['kernel']=='warp')/1000;b=s.median(v['wall_us'] for v in r if v['mode']==m and v['kernel']=='cta')/1000;text.append(f'|{m}|{a:.3f}|{b:.3f}|{(b/a-1)*100:+.2f}%|')
text+=['','随机地址和冷缓存是两种不同条件。sparse_state只验证温热随机地址；没有验证真实冷页DMA/缓存争用。所有HBF数值仍是条件模拟，不能根据小样本百分比选择生产实现。']
(P/'FAST_CTA.md').write_text('\n'.join(text)+'\n');(P/'fast_analysis.json').write_text(json.dumps(rows,indent=2))
