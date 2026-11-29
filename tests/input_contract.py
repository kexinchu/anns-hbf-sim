"""Independent decimal grammar, rejected-input admission, and valid trace equivalence."""
import json,pathlib,re,subprocess,sys,os
turnover,online=map(lambda x:str(pathlib.Path(x).resolve()),sys.argv[1:3])
out=pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
reference=pathlib.Path(sys.argv[4]) if len(sys.argv)>4 else None
(out/'verdict.json').write_text('{"valid":false}')
def run(exe,args,data):
 return subprocess.run([exe,*args],input=data.encode(),capture_output=True,timeout=90)
# Independent Python lexical/integer specification, not a call into the C++ parser.
def decimal(token,limit):
 return bool(re.fullmatch('[0-9]+',token)) and int(token)<=limit
bad_tokens=['junk','4294967296','18446744073709551616','9'*128,'-0','-1','+0','0x0','0.0','0_0','0junk','\x00','１２']
negative=[]
for label,exe,args,limit in [('turnover',turnover,['256','1','1','payload-v3'],4095),('online',online,['1','1','1000'],1023)]:
 for token in bad_tokens:
  assert not decimal(token,limit)
  for suffix in ['', '\n']:
   negative.append((label,exe,args,'0 '+token+suffix))
 for i,value in enumerate(['4294967552','4294967297','4294967297']):
  a=args.copy();a[i]=value;negative.append((label,exe,a,'0'))
 for value in ['1junk','+1','-0','1.0','']:
  a=args.copy();a[1]=value;negative.append((label,exe,a,'0'))
 negative.append((label,exe,args,''))
negative.extend([
 ('turnover',turnover,['256','1','1','payload-v3'],'0 1'),
 ('turnover',turnover,['256','1','1','payload-v3'],'0 4096'),
 ('online',online,['1','1','1000'],'0 1024'),
 ('online',online,['1','1','1000'],'\n'),
 ('online',online,['1','1','1000'],'0\n\n'),
 ('online',online,['1','1','1000'],'0\n'*33),
 ('online',online,['1','1','1000'],' '.join(['0']*1025)),
])
records=[]
for label,exe,args,data in negative:
 r=run(exe,args,data)
 assert r.returncode!=0 and not r.stdout and r.stderr,(label,args,data,r.returncode,r.stdout)
 assert b'initialization-start' not in r.stderr,'invalid input reached simulation'
 records.append({'binary':label,'argv':args,'stdin':data,'exit':r.returncode,'stderr':r.stderr.decode()})
# The synchronized standard input may expose a read error as eofbit only.
# Check a real OS read failure, not just malformed text or an empty input.
if os.name=='posix':
 for label,exe,args in [('turnover',turnover,['256','1','1','payload-v3']),('online',online,['1','1','1000'])]:
  fd=os.open(str(out),os.O_RDONLY)
  try:r=subprocess.run([exe,*args],stdin=fd,capture_output=True,timeout=30)
  finally:os.close(fd)
  assert r.returncode!=0 and not r.stdout and b'input stream failure' in r.stderr
  records.append({'binary':label,'stdin':'directory fd (read error)','exit':r.returncode,'stderr':r.stderr.decode()})
(out/'negative.json').write_text(json.dumps(records,ensure_ascii=True,indent=2))
positive=[]
for mode in ['service-v2','payload-v3']:
 positive.append(('turnover',turnover,['256','2','2',mode],'0 256 4096\n','0000\t0256\r\n004096'))
for layout in [[],['u8-128'],['u8-100'],['f32-768']]:
 positive.append(('online',online,['2','4','1000',*layout],'0 1\n2 3\n','0000\t0001\r\n0002 0003'))
positive.append(('online',online,['1','1','1000'],'1023\n','0001023'))
for i,(label,exe,args,canonical,spelling) in enumerate(positive):
 a=run(exe,args,canonical);b=run(exe,args,spelling)
 assert a.returncode==b.returncode==0 and a.stdout==b.stdout and a.stderr==b.stderr
 (out/f'{i}.stdout').write_bytes(a.stdout);(out/f'{i}.stderr').write_bytes(a.stderr)
 if reference:
  old=run(str(reference/('turnover_probe' if label=='turnover' else 'haven_online_probe')),args,canonical)
  assert old.returncode==0 and (old.stdout,old.stderr)==(a.stdout,a.stderr),'valid trace changed'
verdict={'valid':True,'negative_cases':len(records),'positive_spelling_differentials':len(positive),'before_after_differentials':len(positive) if reference else 0,'performance_ready':False}
(out/'verdict.json').write_text(json.dumps(verdict,indent=2));print(verdict)
