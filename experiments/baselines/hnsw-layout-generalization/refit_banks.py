import argparse,json
from pathlib import Path
import numpy as np
from bank_layout import fit_banks
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('method')
p.add_argument('--train',default='train')
p.add_argument('--strict',action='store_true')
a=p.parse_args()
values=np.load(ROOT/'layouts'/f'{a.method}.npy')
pages=values//8 if values.max()>=len(values)//8+1 else values
name=a.method+('_strict' if a.strict else '')
if name!=a.method:np.save(ROOT/'layouts'/f'{name}.npy',values)
traces=json.loads((ROOT/f'{a.train}_trace.json').read_text())
banks=fit_banks(traces,pages,slots=1 if a.strict else 2)
np.save(ROOT/'layouts'/f'{name}_banks.npy',banks)
print(name,flush=True)
