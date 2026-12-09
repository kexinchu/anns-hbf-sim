import subprocess,sys
server=sys.argv[1]
def run(lines):return subprocess.run([server],input='\n'.join(lines)+'\n',text=True,capture_output=True,timeout=30)
p=run(['0 128 1 512000000','100000000 512 2 0 512','QUIT']);assert p.returncode==0,p.stderr
last=0
for i,(line,duration,physical) in enumerate(zip(p.stdout.splitlines()[1:],[0,100000000],[128,1024]),1):
 tag,seq,start,mem,end,bursts,count=line.split();seq,start,mem,end,bursts,count=map(int,[seq,start,mem,end,bursts,count])
 assert tag=='DONE' and seq==i and start==last+1 and mem>start and end==max(mem,start+duration) and count==physical and bursts>0;last=end
for bad in ['-1 128 1 0','0 128 0','0 129 1 0','0 512 1 1073741824','0 512 2 0','0 128 1 0 junk']:
 assert run([bad]).returncode!=0,bad
print('PASS independent causal/byte checks and six malformed sequences')
