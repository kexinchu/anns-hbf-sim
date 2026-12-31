"""Check the FAST section 2 revision against the prior text and frozen tables."""
import csv, re
from pathlib import Path
from hashlib import sha256

def csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

paper = Path("paper")
tex = (paper/"sections/background.tex").read_text()
assert tex.count(r"\subsection{")==3
assert tex.count(r"\textbf{Observation")==2
assert tex.count(r"\label{tab:refresh}")==1
assert tex.count(r"\ref{tab:refresh}")>=1
bib=(paper/"references.bib").read_text()
for key in re.findall(r'\\cite\{([^}]+)\}',tex):
    for k in key.split(','):
        assert bib.count("{"+k+",")==1,k
print("Unique citation keys and section labels OK")
base=Path("experiments/E033_spann-refresh/analysis")
data=[r for r in csv_rows(base/"closed.csv") if r["X"] in ("0","1000000") and r["rate"]=="0" and r["domains"]=="64" and r["us"] in ["0","1000","2000","4000"]]
assert len(data)==4
results=[]
for r in data:
    val=["Off" if r["us"]=="0" else str(int(r["us"])//1000),f"{float(r['exposed_us'])/1000:.3f}",f"{float(r['qps']):,.0f}",f"{float(r['mean_ms']):.2f}",f"{float(r['p99_ms']):.2f}"]
    results.append(val)
    print(*val)
table=tex.split(r"\label{tab:refresh}",1)[1].split(r"\midrule",1)[1].split(r"\bottomrule",1)[0]
assert [[v.strip() for v in line.strip().rstrip("\\").split("&")] for line in table.splitlines() if "&" in line]==results
assert len(cov:=csv_rows(base/"coverage.csv"))==64 and all(int(r["domains"])==64 for r in cov)
pair = csv_rows("docs/research/fast28-refresh-20261228/paired.csv")
none=[r for r in pair if int(r["triggers"])==0]
m=next(r for r in data if r["us"]=="2000")
duration=float(m["cycle_us"])*len(pair)/1000
events=sum(int(r["triggers"]) for r in pair)
loss=100*(1-float(m["qps"])/float(data[0]["qps"]))
duty=events*2/(64*duration)*100
assert (len(pair),len(none),sum(float(r["delta_ms"])>1 for r in none),events)==(256,95,45,237)
assert round(duty,2)==1.03 and round(loss,2)==35.22
assert abs(duty-float(m["die_write_pct"]))<1e-8
assert abs(loss+float(m["qps_change_pct"]))<1e-8
print(f"64 groups span all 64 dies. 237 pauses over 256 instances. 45/95. Duration {duration:.3f} ms, write fraction {duty:.2f}%, QPS loss {loss:.2f}%.")
print("SHA256",sha256(tex.encode()).hexdigest())
