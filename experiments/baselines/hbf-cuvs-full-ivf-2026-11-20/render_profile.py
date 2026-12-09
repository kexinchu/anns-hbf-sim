"""Render existing remote Nsight traces; does not rerun the experiment."""
import json
from pathlib import Path
from html import escape

P = Path(__file__).resolve().parent
trace = json.loads((P / 'full_vs_composed.trace.json').read_text())
summary = json.loads((P / 'trace_summary.json').read_text())
html = '''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>cuVS IVF-Flat vs grouped GEMM — A6000 profile</title>
<style>body{font:16px system-ui;margin:32px;color:#193247;background:#f7fafc}h1{font-size:26px}p{max-width:1100px;line-height:1.65}button,select{font:inherit;padding:8px;margin:4px}svg{background:white;border:1px solid #ccd8e0;width:100%;height:auto}table{border-collapse:collapse;width:100%;background:white;font-size:14px}td,th{padding:9px;border-bottom:1px solid #dde5ec;text-align:left}td:last-child{word-break:break-all}#detail{padding:16px;background:#e8f0f7;white-space:pre-wrap;word-break:break-all}section{margin:24px 0}.muted{color:#536777}</style>
<h1>A6000 · B=2048 · IVF-Flat 检索时间线</h1>
<p>真实 Nsight Systems 捕获。上层为 CPU/NVTX 端点，下一层为 GPU kernel 执行区间；横轴是经过时间。这是时间线式 flame chart，不是 CPU 调用栈采样火焰图。所有 kernel 保留原始起点、持续时间和名称，空白不归因到某个 kernel。</p>
<p><b>cuVS scan = 距离计算 + 融合 top-k</b>，无法从这个 trace 中拆出纯 distance 时间。当前组合分别执行 GEMM 和选择。不要将两者的 kernel 比值称作“纯距离计算加速”。</p>
<label>捕获轮次 <select id="run"><option value="1">第 2 轮（默认）</option><option value="0">第 1 轮</option></select></label>
<label>横轴 <select id="scale"><option value="common">共同时间尺度</option><option value="individual">每条路径独立放大</option></select></label>
<button id="reset">恢复全部区间</button>
<p class="muted">拖动图中的区间可放大；点击 kernel 查看精确耗时、launch 配置与完整名称。两路径分别以自身端点起始时刻对齐，并非同时执行。微小事件不扩宽，以免歪曲占比。</p>
<div id="charts"></div><pre id="detail">点击 GPU kernel 查看详情。</pre>
<h2>当前捕获的核心阶段</h2><div id="compare"></div>
<p>本页为 profiler 捕获；正式无 profiler 的 12 轮均值：cuVS 1348.394 ms，组合 48.093 ms。当前默认捕获的组合端点约 48.541 ms。第一轮端点有额外开销，不与正式均值混用。</p>
<h2>全部 kernel 明细（按耗时排序）</h2><div id="table"></div>
<p>GPU-resident FP32 index，Text2Image10M，D=200，IVF4096，nprobe=256，k=10。无 HBF 实测。cuVS 26.02；两路径 top-10 集合一致。原始文件：full_vs_composed.nsys-rep；Chrome/Perfetto trace：full_vs_composed.trace.json。</p>
<script>
const trace=__TRACE__, summaries=__SUMMARY__;
const $=id=>document.getElementById(id), ns='http://www.w3.org/2000/svg';let windows={};
function elem(tag,attr,text){const e=document.createElementNS(ns,tag);for(const [k,v]of Object.entries(attr))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;return e}
function short(n){if(n.includes('interleaved_scan_kernel'))return 'cuVS scan: distance + fused top-k';if(n.includes('cutlass_grouped'))return 'Grouped GEMM: distance';if(n.includes('official_select'))return 'cuVS whole-list top-k';if(n.includes('block_kernel'))return 'Coarse top-k';if(n.includes('ampere_sgemm'))return 'Coarse GEMM';return n.length>80?n.slice(0,80)+'…':n}
function color(n){return n.includes('interleaved_scan')?'#d16c35':n.includes('cutlass_grouped')?'#2c8cba':n.includes('official_select')?'#7c62b1':'#5b9983'}
function render(){const run=$('run').value, endpoints=trace.traceEvents.filter(e=>e.pid===2&&e.name.endsWith('_'+run));$('charts').replaceChildren();$('table').replaceChildren();$('compare').replaceChildren();const max=Math.max(...endpoints.map(e=>e.dur));
 for(const ep of endpoints){const section=document.createElement('section'),title=document.createElement('h2');title.textContent=(ep.name.startsWith('cuvs')?'cuVS 完整 IVF-Flat':'按 list 聚合 GEMM + cuVS 选择器')+' — '+(ep.dur/1000).toFixed(3)+' ms';section.append(title);const svg=elem('svg',{viewBox:'0 0 1200 164'});section.append(svg);$('charts').append(section);const full=$('scale').value==='common'?max:ep.dur,[lo,hi]=windows[ep.name]||[0,full],width=1080,left=100,tox=t=>left+(t-lo)/(hi-lo)*width;
 for(let i=0;i<=5;i++){let t=lo+(hi-lo)*i/5,x=tox(t);svg.append(elem('line',{x1:x,y1:28,x2:x,y2:140,stroke:'#dde5ec'}),elem('text',{x,y:20,'font-size':13},(t/1000).toFixed(3)+' ms'))}
 svg.append(elem('text',{x:5,y:65,'font-size':13},'端点'),elem('text',{x:5,y:118,'font-size':13},'GPU'));
 function block(event,start,duration,y,fill,label){let a=Math.max(start,lo),b=Math.min(start+duration,hi);if(b<=a)return;const x=tox(a),w=tox(b)-x;const rect=elem('rect',{x,y,width:w,height:34,fill});rect.append(elem('title',{},label+' | '+(duration/1000).toFixed(6)+' ms'));rect.onclick=()=>{$('detail').textContent=JSON.stringify({name:event.name,start_relative_ms:start/1000,duration_ms:duration/1000,...event.args},null,2)};svg.append(rect);if(w>140)svg.append(elem('text',{x:x+5,y:y+22,fill:'white','font-size':13,'pointer-events':'none'},label.slice(0,Math.floor(w/7))))}
 block(ep,0,ep.dur,42,'#36556c',ep.name);
 const kernels=trace.traceEvents.filter(e=>e.pid===1&&e.args.endpoint===ep.name);for(const k of kernels)block(k,k.ts-ep.ts,k.dur,94,color(k.name),short(k.name));let down=null;svg.onpointerdown=e=>{down=e.clientX};svg.onpointerup=e=>{if(down===null||Math.abs(e.clientX-down)<6)return;const r=svg.getBoundingClientRect(),pos=x=>Math.max(0,Math.min(1,((x-r.left)/r.width*1200-left)/width));let a=pos(Math.min(down,e.clientX)),b=pos(Math.max(down,e.clientX));if(b>a){windows[ep.name]=[lo+a*(hi-lo),lo+b*(hi-lo)];render()}down=null};
 const s=summaries.find(s=>s.name===ep.name),head=document.createElement('h3');head.textContent=title.textContent;$('table').append(head);const table=document.createElement('table');let tr=document.createElement('tr');for(const h of ['GPU 总耗时 (ms)','调用次数','原始 kernel 名称']){const th=document.createElement('th');th.textContent=h;tr.append(th)}table.append(tr);for(const k of s.kernels){tr=document.createElement('tr');for(const v of [k.ms.toFixed(6),k.count,k.name]){const td=document.createElement('td');td.textContent=v;tr.append(td)}table.append(tr)}$('table').append(table);
 const p=document.createElement('p');p.textContent=title.textContent+'；'+s.kernels.slice(0,2).map(k=>short(k.name)+' '+k.ms.toFixed(3)+' ms').join('；');$('compare').append(p);
 }}
$('run').onchange=$('scale').onchange=()=>{windows={};render()};$('reset').onclick=()=>{windows={};render()};render();
</script></html>'''
(P / 'profile_flamechart.html').write_text(html.replace('__TRACE__', json.dumps(trace)).replace('__SUMMARY__', json.dumps(summary)))

# A static preview uses the second captured pair; scale is independent per row.
rows = [next(s for s in summary if s['name'] == n) for n in ['cuvs_full_B2048_1', 'composed_B2048_1']]
parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="490" viewBox="0 0 1200 490"><rect width="1200" height="490" fill="#f7fafc"/><g font-family="Arial,sans-serif" fill="#193247"><text x="32" y="38" font-size="24">A6000 / B=2048: measured GPU flame chart</text><text x="32" y="67" font-size="15">Independent scale per path. Real event offsets; second captured pair. Not a sampled CPU call stack.</text>']
for i, s in enumerate(rows):
    ep = next(e for e in trace['traceEvents'] if e['name'] == s['name'])
    y = 110 + 155*i
    label = 'cuVS IVF-Flat' if i == 0 else 'Grouped GEMM + cuVS top-k'
    parts.append(f'<text x="32" y="{y}" font-size="19">{label}: {s["wall_ms"]:.3f} ms endpoint</text>')
    parts.append(f'<rect x="32" y="{y+16}" width="1136" height="30" fill="#36556c"/><text x="42" y="{y+37}" fill="white" font-size="14">CPU / NVTX retrieval endpoint</text>')
    for k in trace['traceEvents']:
        if k['pid'] != 1 or k['args']['endpoint'] != ep['name']:
            continue
        x = 32 + (k['ts']-ep['ts'])/ep['dur']*1136
        w = k['dur']/ep['dur']*1136
        n = k['name']
        col = '#d16c35' if 'interleaved_scan' in n else '#2c8cba' if 'cutlass_grouped' in n else '#7c62b1' if 'official_select' in n else '#5b9983'
        parts.append(f'<rect x="{x}" y="{y+51}" width="{w}" height="36" fill="{col}"><title>{escape(n)}: {k["dur"]/1000:.6f} ms</title></rect>')
        if w > 200:
            name = 'distance + fused top-k' if 'interleaved_scan' in n else 'GEMM distance' if 'cutlass_grouped' in n else 'top-k'
            parts.append(f'<text x="{x+5}" y="{y+74}" fill="white" font-size="14">{name}: {k["dur"]/1000:.3f} ms</text>')
    parts.append(f'<text x="32" y="{y+108}" font-size="13">0 ms</text><text x="1050" y="{y+108}" font-size="13">{s["wall_ms"]:.3f} ms</text>')
parts.append('<text x="32" y="431" font-size="16">cuVS fused scan: 1346.672 ms | grouped distance: 34.055 ms | local top-k: 10.195 ms</text><text x="32" y="461" font-size="15">Fused scan / (GEMM + local top-k) = 30.43x; this is NOT a pure-distance speedup.</text></g></svg>')
(P / 'profile_overview.svg').write_text(''.join(parts))
print('Rendered offline HTML and SVG from existing measured trace.')
