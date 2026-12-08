from pathlib import Path
import csv,json
P=Path(__file__).resolve().parent
rows=list(csv.DictReader((P/'threshold_raw.csv').open()));units=rows[0];out=[]
for r in rows[1:]:
 d={'kernel':r['Kernel Name']}
 for k in ['dram__bytes_read.sum','dram__bytes_write.sum','launch__registers_per_thread','sm__warps_active.avg.pct_of_peak_sustained_active']:
  v=float(r[k].replace(',',''));u=units[k]
  if k.startswith('dram'):v*= {'byte':1,'Kbyte':1000,'Mbyte':1e6,'Gbyte':1e9}.get(u,1)
  d[k]=v
 out.append(d)
(P/'hardware_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
