"""Independent metamorphic oracle for the versioned serial-payload boundary."""
import subprocess,sys
exe=sys.argv[1]
def run(lines,args=('--serial-stages-v2',)):
 return subprocess.run([exe,*args],input='\n'.join(lines+['QUIT'])+'\n',capture_output=True,text=True,timeout=30)
def first(duration):
 p=run([f'{duration} 512 1 0']);assert p.returncode==0,p.stderr
 return list(map(int,p.stdout.splitlines()[1].split()[1:]))
z=first(0);a=first(10**8);b=first(2*10**8)
# Increasing consumer duration cannot conceal or change the preceding memory service.
assert z[2]==a[2]==b[2] and a[3]-z[3]==b[3]-a[3]==10**8
assert a[3]-a[1]>10**8 and a[3]-10**8==a[2]
p=run(['COMPUTE 1234','0 128 1 512000000','COMPUTE 55']);assert p.returncode==0,p.stderr
lines=p.stdout.splitlines();assert lines[1]=='STEP 0 1234'
r=list(map(int,lines[2].split()[1:]));assert r[1]==1235 and r[2]==r[3] and r[-1]==128
assert lines[3]==f'STEP {r[3]} {r[3]+55}'
for bad in ['COMPUTE -1','COMPUTE 1000000000001','COMPUTE 1 junk','COMPUTE nope','-1 128 1 0','0 128 0','0 129 1 0','0 512 1 1073741824','0 512 2 0','0 128 1 0 junk']:
 assert run([bad]).returncode!=0,bad
assert run([],('--typo',)).returncode!=0
print('PASS: independent serial causality, nonmasked memory, compute sensitivity, 11 negative cases')
