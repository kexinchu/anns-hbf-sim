from pathlib import Path
p=Path('/home/kec23008/hbf-gemm-iterator-2026-11-20')
s=(p/'boolAB.cu').read_text()
s=s.replace('bool valid[N];','bool valid[N];bool active=true;')
start=s.index(' CUTLASS_DEVICE void clear_mask(');end=s.index(' CUTLASS_DEVICE void load(',start)
s=s[:start]+''' CUTLASS_DEVICE void clear_mask(bool enable=true){active=active&&!enable;}\n'''+s[end:]
s=s.replace('else pred=valid[j];','else pred=valid[j]&&active;')
(p/'activeAB.cu').write_text(s)
# Isolate the count-based iterator on only one operand.
s=(p/'countAB.cu').read_text()
(p/'countA.cu').write_text(s.replace('using IB=FixedIterator<typename Original::IteratorB,false,1>;','using IB=typename Original::IteratorB;'))
(p/'countB.cu').write_text(s.replace('using IA=FixedIterator<typename Original::IteratorA,true,1>;','using IA=typename Original::IteratorA;'))
