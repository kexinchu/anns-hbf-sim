"""Test the mandatory resident arrays at 100M before corpus ingestion."""
import json
import cupy as cp
from prepare import S

def main():
    rows=[]
    for bits in (1,7):
        n=100_000_000
        # Short/extension codes, three short factors, two extension factors, PID.
        need=n*(64*bits+3*4+2*4+4)
        try:
            ptr=cp.cuda.runtime.malloc(need)
        except cp.cuda.runtime.CUDARuntimeError as exc:
            message=str(exc)
        else:
            cp.cuda.runtime.free(ptr)
            message='allocated'
        rows.append(dict(rows=n,bits=bits,index_arrays_bytes=need,budget=7*2**30,result=message))
    (S/'results/capacity.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
