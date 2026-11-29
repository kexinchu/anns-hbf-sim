"""Exact rational oracle with rounding after each declared binary64 operation."""
import fractions,json,math,pathlib,random,struct,subprocess,sys,gzip
F=fractions.Fraction
exe=sys.argv[1];rng=random.Random(72931)
out=pathlib.Path(sys.argv[2]) if len(sys.argv)>2 else None
if out:out.mkdir(parents=True,exist_ok=True)
run_number=0
def f32(bits):return struct.unpack('>f',struct.pack('>I',bits))[0]
def token(x):return struct.pack('>f',x).hex()
def rounded(f):return F.from_float(float(f))
def score(a,q):
 total=F(0)
 for x,y in zip(a,q):
  delta=rounded(F.from_float(x)-F.from_float(y))
  square=rounded(delta*delta);total=rounded(total+square)
 return float(total)
def run(q,rows):
 raw=str(len(rows))+'\n'+' '.join(map(token,q))+'\n'
 raw+=''.join(str(i)+' '+' '.join(map(token,v))+'\n' for i,v in rows)
 global run_number
 r=subprocess.run([exe],input=raw,text=True,capture_output=True,timeout=20)
 if out:
  stem=out/str(run_number);stem.with_suffix('.input.gz').write_bytes(gzip.compress(raw.encode(),mtime=0))
  stem.with_suffix('.stdout').write_text(r.stdout);stem.with_suffix('.stderr').write_text(r.stderr)
  stem.with_suffix('.status.json').write_text(json.dumps(dict(exit_code=r.returncode))+'\n')
 run_number+=1
 return r
passed=0;negative=0
for case,n in enumerate([1,7,100,256,257,513]):
 pool=[0.0,-0.0,f32(1),f32(0x80000001),f32(0x007fffff),f32(0x00800000),f32(0x7f7fffff),-f32(0x7f7fffff)]
 pool += [f32(rng.randrange(0x7f800000) | (rng.randrange(2)<<31)) for _ in range(80)]
 if case%2:
  # Keep magnitudes comparable so extreme terms cannot mask fractional errors.
  pool=[f32(rng.randrange(0x3e000000,0x41000000) | (rng.randrange(2)<<31)) for _ in range(80)]+[0.0,-0.0]
 # Separate comparable-magnitude fractions from extreme-exponent cases.
 q=[rng.choice(pool) for _ in range(768)]
 ids=rng.sample(range(1024),n)
 rows=[(i,[rng.choice(pool) for _ in range(768)]) for i in ids]
 if n>1:rows[1]=(rows[1][0],rows[0][1][:]) # exact tie, ID ordering independent of input order
 r=run(q,rows);assert r.returncode==0,r.stderr
 actual={};top=[]
 for line in r.stdout.splitlines():
  kind,i,v=line.split();i=int(i);v=float(v)
  if kind=='score':assert i not in actual;actual[i]=v
  else:assert kind=='top';top.append((v,i))
 expected={i:score(v,q) for i,v in rows}
 assert actual==expected,(case,'distance mismatch')
 assert top==sorted((v,i) for i,v in expected.items())[:min(n,100)]
 passed+=1
for value in [float('nan'),float('inf'),-float('inf')]:
 q=[0.0]*768;row=[0.0]*768
 for where in ['query','data']:
  a=q[:];b=row[:];(a if where=='query' else b)[767]=value
  r=run(a,[(0,b)]);assert r.returncode!=0 and not r.stdout;negative+=1
for raw in ['0\n','1\nnot-a-float\n','1025\n']:
 r=subprocess.run([exe],input=raw,text=True,capture_output=True,timeout=5);assert r.returncode!=0;negative+=1
print(json.dumps(dict(rational_rounding_cases=passed,candidates=sum([1,7,100,256,257,513]),negative_checks=negative,arithmetic='binary32 storage; binary64 subtract/multiply/add separately rounded; no FMA',hardware_calibrated=False,performance_ready=False)))
