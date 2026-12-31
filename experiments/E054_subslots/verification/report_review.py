"""Check the Chinese result tables and local references after the data review."""
from pathlib import Path
import csv
import re
from reference import E, read

a={q["name"]:q for q in read(E/"analysis/main.csv")}
doc=(E/"analysis/report.md").read_text()
sections=doc.split("## 3")
assert len(sections)==2
cells=rows=links=0
for section,cols in zip(sections,("peak_GiB qps useful_GBs wire_GBs any_pct mean_ms p99_ms","slot_us lead_gap_us wait_us base_us contention_us control_us cycle_us")):
    for line in section.splitlines():
        if not line.startswith("| "):continue
        p=[s.strip().replace("*","").replace(",","").replace("¹","") for s in line.strip("|").split("|")]
        if p[0].startswith(("配置","每批")):continue
        k=p[0].lower().replace("/","")
        k="fp32" if k.startswith("e039") else "fit320" if k.startswith("e053") else k
        if k.endswith("l"+k[1:].split("l")[0]):k=k.split("l")[0]
        for field,value in zip(cols.split(),p[1:],strict=True):
            expected=float(a[k][field])
            digits=len(value.split(".")[-1]) if "." in value else 0
            assert float(value)==round(expected,digits),(k,field,value,expected)
            cells+=1
        rows+=1
assert rows==19
for path in [E/"analysis/report.md",E/"README.md",E/"verification/review.md"]:
    for target in re.findall(r"\]\(([^() ]+)\)",path.read_text()):
        if target.startswith(("https://","http://","#")):continue
        assert (path.parent/target.split("#")[0]).exists(),(path,target)
        links+=1
print("PASS",rows,"report rows",cells,"numeric entries",links,"local references")
