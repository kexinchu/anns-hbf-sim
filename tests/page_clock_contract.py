"""Independent max-plus causal oracle and rejected protocol sequences."""
import pathlib,subprocess,sys,tempfile
server=sys.argv[1]
def run(lines,ok):
 p=subprocess.run([server,'8','8','--cuda-envelope-v1'],input='\n'.join(lines)+'\n',text=True,capture_output=True,timeout=30)
 assert (p.returncode==0)==ok,(lines,p.stdout,p.stderr)
 return p.stdout.splitlines()[1:]
for durations in ([0,10000000,1],[100000000,0,999]):
 lines=[]
 for value in durations:lines+=['FETCH 0 1','CONSUME '+str(value)]
 result=run(lines+['QUIT'],True);last=0
 for i,duration in enumerate(durations):
  f=result[2*i].split();assert f[0]=='FETCHED' and int(f[2])==2
  fetched=int(f[1]);assert fetched>last
  c=result[2*i+1].split();assert c[0]=='CONSUMED'
  start,mem,gpu,end=map(int,c[1:])
  assert start==fetched+1 and mem>start and gpu==start+duration
  assert end==max(mem,gpu);last=end
for lines in (['CONSUME 1'],['FETCH 0','FETCH 1'],['FETCH 0','QUIT'],['FETCH 0'],['FETCH 0','CONSUME -1'],['FETCH 0','CONSUME 1000000000001'],['FETCH 8'],['FETCH'],['FETCH 0','CONSUME 1 garbage'],['0']):run(lines,False)
print('PASS independent causal oracle and 10 negative sequences')

with tempfile.TemporaryDirectory() as directory:
 pages=pathlib.Path(directory)/'pages.txt'
 args=[server,'500000','8','--init-pages',str(pages)]
 pages.write_text('1\n262145\n499999\n')
 accepted=subprocess.run(args,input='499999 1 262145\nQUIT\n',text=True,
                         capture_output=True,timeout=30,check=True)
 ready,done=accepted.stdout.splitlines()
 status,tick,count=done.split()
 assert ready=='READY 500000 8' and status=='DONE' and int(tick)>0 and count=='3'
 missing=subprocess.run(args,input='499967\n',text=True,capture_output=True,timeout=30)
 assert missing.returncode!=0 and missing.stdout.splitlines()==[ready]
 pages.write_text('1\n1\n')
 duplicate=subprocess.run(args,input='QUIT\n',text=True,capture_output=True,timeout=30)
 assert duplicate.returncode!=0 and not duplicate.stdout
print('PASS sparse page initialization, NAND prefix handling and two negative cases')
