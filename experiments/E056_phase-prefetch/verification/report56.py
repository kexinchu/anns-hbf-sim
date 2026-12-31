"""Check all rounded body table values against the independently verified scoreboard."""
from base56 import E,read
import re

data={v["name"]:v for v in read(E/"analysis/main.csv")}
doc=E/"analysis/report.md"
sections=[]
for block in doc.read_text().split("\n\n"):
    if block.startswith("| "):
        sections.append([[t.strip().replace(",","").replace("−","-").replace("*","") for t in row.strip("|").split("|")] for row in block.splitlines()[2:]])
mappings=[
 ("base basex2 phase2000 phase2400 phase4800 guard2400w75 matchguard2400w75","loss_us wait_us net_saved_us qps useful_GBs any_pct mean_ms p99_ms"),
 ("basexphase phase2000xpaired basexguard guard2400w75xpaired","fee_us loss_us wait_us qps useful_GBs any_pct mean_ms p99_ms"),
 ("base basex2 phase2000 phase2400 phase4800 guard2400w75 guard2400w75xpaired","rx_front_us rx_score_us rx_wait_us rx_other_us rx_fee_us")]
n=0
for block,(order,titles) in zip(sections,mappings,strict=True):
    for name,row in zip(order.split(),block,strict=True):
        values=[cell.strip() for q in row[1:] for cell in q.split("/")]
        for col,q in zip(titles.split(),values,strict=True):
            old=float(data[name][col])
            tolerance=.5*10**(-len(q.partition(".")[2]))+1e-9
            assert abs(old-float(q))<=tolerance,(name,col,q,old)
            n+=1
links=0
for path in (E/"README.md",doc,E/"verification/review.md"):
    for target in re.findall(r"\]\(([^() ]+)\)",path.read_text()):
        if target.startswith(("http://","https://","#")):continue
        assert (path.parent/target.split("#")[0]).exists(),target
        links+=1
print("PASS",n,"body values and",links,"local references")
