import pathlib,json,sys,numpy as np
p=pathlib.Path(sys.argv[1]);r=json.loads((p/'records.json').read_text());s=json.loads((p/'summary.json').read_text());out=[]
for v in s['selected']:
 if not v['matched_to_baseline'] or v['variant']=='natural-node':continue
 base=next(x for x in s['selected'] if x['target']==v['target'] and x['variant']=='natural-node')
 def rows(t):return sorted([x for x in r if x['split']=='validation' and x['variant']==t['variant'] and x['beam']==t['beam']],key=lambda x:x['query'])
 a=rows(base);b=rows(v);assert [x['query'] for x in a]==[x['query'] for x in b]
 rng=np.random.default_rng(481);idx=rng.integers(0,len(a),(2000,len(a)));ratios={}
 for metric in ['rounds','dependency_batches','hbf_bytes','distance_evaluations']:
  av=np.array([x[metric] for x in a]);bv=np.array([x[metric] for x in b]);bs=bv[idx].mean(1)/av[idx].mean(1)
  ratios[metric]={'ratio':float(bv.mean()/av.mean()),'paired_bootstrap_95pct':list(map(float,np.quantile(bs,[.025,.975]))),'queries_lower':int(np.sum(bv<av))}
 out.append({'target':v['target'],'variant':v['variant'],'beam':v['beam'],'baseline_beam':base['beam'],'ratios':ratios})
(p/'paired.json').write_text(json.dumps(out,indent=2))
