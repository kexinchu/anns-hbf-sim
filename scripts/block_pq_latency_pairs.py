import pathlib,json,sys,numpy as np
p=pathlib.Path(sys.argv[1]);allout={}
for fn in ['cpu-latency.json','gpu-latency.json','wire-latency.json']:
 if not (p/fn).exists():continue
 r=json.loads((p/fn).read_text())['records'];expected=2 if fn.startswith('wire') else 3
 assert all(sum(v['variant']==name and v['query']==qi for v in r)==expected for name in {x['variant'] for x in r} for qi in {x['query'] for x in r})
 def times(name):return {qi:np.mean([v['e2e_seconds'] for v in r if v['variant']==name and v['query']==qi]) for qi in sorted({v['query'] for v in r})}
 base=times('reordered-k0');out=[]
 for name in sorted({v['variant'] for v in r}):
  b=times(name);assert b.keys()==base.keys();av=np.array(list(base.values()));bv=np.array(list(b.values()));ix=np.random.default_rng(481).integers(0,len(av),(2000,len(av)));rat=bv[ix].mean(1)/av[ix].mean(1)
  out.append({'variant':name,'mean_latency_ratio_to_k0':float(bv.mean()/av.mean()),'paired_query_bootstrap95':list(map(float,np.quantile(rat,[.025,.975]))),'queries':len(av)})
 allout[fn]=out
(p/'latency-paired.json').write_text(json.dumps(allout,indent=2))
