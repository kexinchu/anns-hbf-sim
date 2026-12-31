"""Launch N single-thread replays in distinct CPU reservations."""
import subprocess,sys
from pathlib import Path
if __name__=='__main__':
    tag,run,pattern,num,start=sys.argv[1:]
    code=Path(__file__).parent
    assert 0<int(num)<=8 and int(start)>=1 and int(start)+int(num)<=15
    jobs=[subprocess.Popen([sys.executable,'-B',code/'record.py',f'clock-{tag}-{i+1:02}',f'replay{i+int(start)}',sys.executable,'-B',code/'replay.py',run,pattern,str(i),num]) for i in range(int(num))]
    rc=[p.wait() for p in jobs]
    print(tag,rc)
    sys.exit(int(any(rc)))
