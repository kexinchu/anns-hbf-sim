"""T231. Verify rounded display values and live local report links from checked CSVs."""
from tables62 import A,E,V,diff,read
import re

def checknum(q,old,where):
    q=q.strip().replace("*","").replace(",","").replace("−","-").replace("%","").replace(" ","")
    old=float(old)
    digits=len(q.partition(".")[2])
    assert abs(old-float(q))<=.5*10**(-digits)+1e-9,(where,q,old)

def table_rows(doc):
    tables=[]
    for block in doc.read_text().split("\n\n"):
        if block.strip().startswith("|"):
            lines=[x for x in block.strip().splitlines() if x.startswith("|")]
            tokens=[[q.strip() for q in line.strip("|").split("|")] for line in lines]
            tables.append((tokens[0],tokens[2:]))
    return tables

def checkall(data):
    seen=set()
    total=0
    for header,rows in table_rows(A/"all.md"):
        for row in rows:
            key=row[0]
            assert key not in seen
            seen.add(key)
            fields="peak_GiB wait_us rx_score_us loss_us score_us fee_us qps useful_GBs any_pct mean_ms p99_ms".split()
            for col,value in zip(fields,row[1:],strict=True):
                checknum(value,data[key][col],(key,col))
                total+=1
    assert set(data)==seen
    print("PASS",len(seen),"all.md cases,",total,"rounded table cells")

def contrasts(data):
    k=0
    for z in read(A/"contrasts.csv"):
        price=z["price"]
        fixed=[v for v in data.values() if v["price"]==price and v["mode"]=="fixed" and float(v["mean_ms"])<=10]
        active=[v for v in data.values() if v["price"]==price and v["mode"]!="fixed" and int(v["fee_ns"])==50 and float(v["mean_ms"])<=10]
        best=lambda items:max(items,key=lambda v:float(v["qps"]))
        x,y=best(active),best(fixed)
        check=dict(fixed=y["name"],dynamic=x["name"],relative_pct=100*(float(x["qps"])/float(y["qps"])-1))
        for key,val in z.items():
            if key.startswith("delta_"):
                col=key[len("delta_"):]
                check[key]=float(x[col])-float(y[col])
        diff(z,check,price)
        k+=1
    print("PASS",k,"independent same-price contrasts")

def links(paths):
    count=0
    for file in paths:
        for path in re.findall(r"\]\(([^() ]+)\)",file.read_text()):
            if path.startswith(("http://","https://","#")):continue
            assert (file.parent/path.split("#")[0]).exists(),(file,path)
            count+=1
    print("PASS",count,"local references")

def supplemental(data):
    n=0
    (_,rows),=table_rows(V/"review.md")
    cols="qps useful_GBs any_pct wait_us loss_us mean_ms p99_ms".split()
    order="base cal-l48 cal-l64 cal-w2-5 cal-a2-5 cal-w2-5s51 cal-a2-5s137".split()
    for key,row in zip(order,rows,strict=True):
        values=[v.strip() for cell in row[1:] for v in cell.split("/")]
        for q,k in zip(values,cols,strict=True):
            checknum(q,data[key][k],(key,k))
            n+=1
    (_,lines),=table_rows(E/"cal/README.md")
    for row,ref in zip(lines,read(E/"results/cal-overlap-001/raw/summary.csv"),strict=True):
        assert int(row[0].split()[0])==int(ref["mib"])
        for k,q in zip(("score_ms","increase_pct","overlap_pct"),row[1:],strict=True):
            checknum(q.split()[0].replace("—","0"),ref[k],("calibration",k))
            n+=1
    print("PASS",n,"review and calibration cells")

def body(data):
    n=0
    errors=[]
    mappings=[
        ("base cal-l2 cal-l3 cal-l16 cal-l48 cal-l64", "peak_GiB qps useful_GBs any_pct mean_ms p99_ms wait_us loss_us"),
        ("base cal-l48 cal-l64 cal-p3 cal-w2-5 cal-a2-5 cal-b2-5", "rx_front_us rx_score_us loss_us wait_us score_us qps useful_GBs"),
        ("cal-w2-5s51 cal-a2-5s137 zero-w2-5s51 zero-a2-5s137", "fee_us qps useful_GBs any_pct mean_ms p99_ms"),
        ("nom-l48 nom-w2-5 nom-a2-5 flat-l48 flat-w2-5 flat-a2-5 zero-l48 zero-w2-5 zero-a2-5 cal-l48 cal-w2-5 cal-a2-5","extra_pre_us extra_score_us qps useful_GBs loss_us")]
    tabs=table_rows(A/"report.md")
    for (header,rows),(names,fields) in zip(tabs,mappings,strict=True):
        for row,key in zip(rows,names.split(),strict=True):
            values=[q.strip() for cell in row[1:] for q in cell.split("/")]
            for val,col in zip(values,fields.split(),strict=True):
                try:checknum(val,data[key][col],(key,col))
                except AssertionError as e:
                    print("DIFFERENCE",e)
                    errors.append(e)
                n+=1
    assert not errors
    text=(A/"report.md").read_text()
    for col,marker in [("cycle_us","慢"),("loss_us","争用高")]:
        val=float(data["nom-a2-5"][col])-float(data["base"][col])
        assert f"{marker} {val:.2f} µs/批" in text,(col,marker,val)
    print("PASS",n,"rounded body cells and 2 nominal deltas")

if __name__=="__main__":
    assert __debug__
    data={z["name"]:z for z in read(A/"main.csv")}
    checkall(data)
    contrasts(data)
    supplemental(data)
    body(data)
    links([V/"README.md",E/"README.md",A/"report.md",E/"cal/README.md",V/"review.md",V/"bound.md"])
