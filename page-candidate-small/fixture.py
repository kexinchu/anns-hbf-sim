"""Tiny immutable FP32 backing. Never used by independent oracle arithmetic."""
import struct
PAGE = 4096

def make_fixture():
    n = 32
    # Integer-valued FP32 keeps exact ties and distances independently auditable.
    vectors = [[float((i*7)%31), float(i%3), 0., 0.] for i in range(n)]
    vectors[9] = vectors[8][:]  # deliberate equal-distance nodes
    edges = [[(i+1)%n, (i+3)%n] for i in range(n)]
    edges[12] = [13, 13]       # deliberate duplicate edge
    edges[30] = []             # empty adjacency
    pages = [list(range(i,i+2)) for i in range(0,n,2)]
    directory = []
    for p, members in enumerate(pages):
        counts = {}
        for i in members:
            for j in edges[i]:
                target=j//2
                if target!=p: counts[target]=counts.get(target,0)+1
        directory.append(sorted(counts,key=lambda x:(-counts[x],x)))
    blob=bytearray()
    for ids in pages:
        data=bytearray()
        for i in ids:
            data += struct.pack('<II4f2I',i,len(edges[i]),*vectors[i],*(edges[i]+[0,0])[:2])
        blob += data + bytes(PAGE-len(data))
    return dict(n=n,d=4,pages=pages,vectors=vectors,edges=edges,directory=directory,
                seeds=[0,16],page_bytes=PAGE),bytes(blob)

def decode(data):
    if len(data)!=PAGE: raise ValueError('short payload')
    records=[]
    for offset in (0,32):
        row=struct.unpack_from('<II4f2I',data,offset)
        if row[1]>2: raise ValueError('invalid degree')
        records.append((row[0],row[2:6],row[6:6+row[1]]))
    return records
