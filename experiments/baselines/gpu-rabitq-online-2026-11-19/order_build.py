from pathlib import Path
import subprocess,shutil
r=Path('/home/kexin/gpu-rabitq-online-20261119');p=r/'main.cpp';s=p.read_text();mark='ivf_rabitq::search_params sp;sp.n_probes=probes;'
s=s.replace(mark,mark+'\n if(getenv("MIN_SORT_PAIRS"))sp.min_sort_pairs=atoi(getenv("MIN_SORT_PAIRS"));',1);p.write_text(s)
f=r/'upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/searcher_gpu_quantize_query.cu'
for v in ['order_baseline','order_control']:
 if v=='order_baseline':f.write_text((r/'query_tile.cu').read_text())
 else:subprocess.run(['python3','control.py'],cwd=r,check=True)
 with open(r/(v+'_build.log'),'w') as out:
  subprocess.run(['python3','build.py'],cwd=r,stdout=out,stderr=subprocess.STDOUT,check=True)
  subprocess.run(['python3','link.py'],cwd=r,stdout=out,stderr=subprocess.STDOUT,check=True)
 shutil.copy(r/'bench',r/('bench_'+v));print('BUILT',v,flush=True)
