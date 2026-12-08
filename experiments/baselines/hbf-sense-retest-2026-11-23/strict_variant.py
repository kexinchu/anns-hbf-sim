"""Generate conservative same-bank read-completion ordering variant remotely."""
import socket
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent;S=P/'strict';S.mkdir(exist_ok=True)
source=(P/'bank_model.cpp').read_text()
source=source.replace('if(e.kind==0){bk.busy=false;', 'if(e.kind==0){')
source=source.replace('else {cbusy[c]=false;', 'else {bk.busy=false;cbusy[c]=false;')
source=source.replace('if(hit){++hits;', 'if(hit){bk.busy=true;++hits;')
(S/'bank_model.cpp').write_text(source)
replay=(P/'replay.py').read_text().replace('==63','==64').replace('([0],63))==84','([0],64))==85').replace('([0,1,2],0))==4','([0,1,2],0))==6')
replay=replay.replace("'double buffer dependency'", "'same-bank read completion before next sense'")
replay=replay.replace('two pinned bank buffers;', 'two retained bank buffers, next sense waits for prior full-page transfer completion;')
(S/'replay.py').write_text(replay)
service=(P/'service_audit.py').read_text().replace('max()*tr+1','max()*(tr+1)').replace('max bank page count times sense plus one transfer','max bank page count times (sense plus transfer)')
(S/'service_audit.py').write_text(service)
for n in ['integrated','traces','run_gpu.py']:
 if not (S/n).exists():(S/n).symlink_to(P/n,target_is_directory=(P/n).is_dir())
