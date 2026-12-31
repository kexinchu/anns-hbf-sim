"""Two sparse releases test that issue cannot advance before the second commit."""
from tempfile import TemporaryDirectory

import numpy as np

from heap import compile_heap


def main():
    with TemporaryDirectory() as tmp:
        fn = compile_heap(tmp)
        pages=np.array([0,1],dtype='i4')
        widths=np.array([1,4],dtype='u1')
        refs=np.array([1,1],dtype='i4')
        segments=np.array([0,1,2],dtype='i4')
        slabs=np.array([0,2],dtype='i4')
        batch=np.array([0],dtype='i4')
        gate=300_000_000
        events=np.array([(0,0,0),(0,4,0),(gate,0,1),(gate,5,0),(2*gate,1,0),
                         (2*gate+5,2,0),(2*gate+10,3,0)],dtype='i8')
        marks=np.zeros((2,6),dtype='i8')
        score=np.zeros((1,8),dtype='i8')
        stat=np.zeros(10,dtype='i8')
        front=np.zeros(2,dtype='i8')
        p=lambda a:a.ctypes.data
        fn(2,p(segments),1,p(slabs),p(batch),p(pages),p(refs),p(widths),len(events),p(events),
           p(marks),p(score),p(stat),p(front))
        np.testing.assert_array_equal(marks[:,0],[0,gate])
        np.testing.assert_array_equal(marks[:,1],marks[:,0])
        np.testing.assert_array_equal(marks[:,3],[60_000_000+16_000+1024,gate+60_000_000+64_000+4096])
        assert stat[8]==2 and stat[9]==5120 and front[1]-front[0]==1024
        print('PASS actual second issue held to second commit, separate sink tail and two transfers')


if __name__ == '__main__':
    main()
