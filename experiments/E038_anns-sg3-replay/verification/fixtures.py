"""Preselected off-path functional checks for the static burst adapter."""
from hashlib import sha256
from pathlib import Path
import struct
import json

HERE = Path(__file__).resolve().parent


def fixtures():
    # Different portions of the address space, four channels, ID saturation.
    hot = [((i*61)%128 + 128*(i//128))*16+7 for i in range(315)]
    # Include both pending reuse and eviction of ready tags at one position.
    reuse = [16*x+1 for x in (0,128,0,0,128,256,1,0,384,1,16,32,16,0,128,1,256,512,512)]
    edge = [0, (1<<27)-1, (1<<27)-17, (1<<26)+5, 255,256,2047,2048,(1<<19)-1,(1<<19),0,0]
    burst = [16*(i%16 + 16*((i//16)%8) + 128*(i//128))+(i&3) for i in range(384)]
    # Sweep crossing parity, phase and arbitration boundaries.
    cross = [16*(a+128*(i//4))+3 for i,a in enumerate((0,2,0,32,16,64,0,2,32,0,6,4,10,0,8))]
    cross_time = [0,32000,33000,2000000,2034000,2034000,2034001,2066000,2157063,2181397,
                  4034000,4068000,4100000,6102000,6200000]
    def paced(pg, gap):
        return [(v,i*gap) for i,v in enumerate(pg)]
    included = HERE.parent/'results/input-001/raw/pages1.u32'
    with open(included,'rb') as stream:
        stream.seek(4*(524288-153))
        tail = struct.unpack('<357I',stream.read(357*4))
    return dict(port=paced(hot,1000), reuse=scheduled_reuse(reuse), edges=paced(edge,1),
                burst=paced(burst,0), ties=list(zip(cross,cross_time)), archived=paced(tail,1000))


def scheduled_reuse(seq):
    return [(v,i*1000 + (i//6)*6000000) for i,v in enumerate(seq)]


def digest(data):
    return sha256(''.join(f'{p} 0 64 {t}\n' for p,t in data).encode()).hexdigest()


if __name__=='__main__':
    print(json.dumps({k:dict(count=len(v),sha256=digest(v)) for k,v in fixtures().items()},indent=2))
