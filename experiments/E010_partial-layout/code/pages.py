"""Each independently addressable batch contains first page, then positive int32 deltas."""
import zlib
import numpy as np


def save(stream,pages):
    a=stream.tell()
    stream.write(zlib.compress(np.diff(pages,prepend=np.int32(0)).astype("<i4",copy=False).tobytes(),1))
    return a,stream.tell()


def load(stream,span):
    a,b=map(int,span)
    stream.seek(a)
    buf=zlib.decompress(stream.read(b-a))
    return np.frombuffer(buf,"<i4").cumsum(dtype="<i4")
