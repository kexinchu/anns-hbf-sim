"""Actual-data arithmetic smoke; not the full six-cell quality/closed-loop result."""
from pathlib import Path
import argparse,json,numpy as np,cupy as cp
from engine import Search,fbin
from reference import adc
p=argparse.ArgumentParser();p.add_argument('--export',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();s=Search(a.export,'/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin','FUNCTIONAL');q=np.asarray(fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')[:4]).copy();dq=cp.asarray(q);rows=[]
for l in (0,1024,3072):
 co,io,n=map(int,s.directory[l]);codes=np.array(s.payload[co:co+n*s.M]).reshape(s.M,n);dc=cp.asarray(codes);lut=cp.empty((4,s.M,256),'f4');out=cp.empty((4,n),'f4');allow=cp.ones(4,'i4')
 s.func['make_lut'](((4*s.M*256+255)//256,),(256,),(dq,cp.asarray(s.centers[l]),s.db,lut,np.int32(4),np.int32(s.M),np.int32(512//s.M)));s.func['adc'](((n+255)//256,4),(256,),(dc,lut,allow,out,np.int32(n),np.int32(s.M),np.int32(4)));got=out.get();ref=np.stack([adc(z,s.centers[l],s.books,codes) for z in q]);err=np.abs(got-ref);assert np.all(err<=2e-5+2e-5*np.abs(ref));rows.append(dict(list=l,count=n,max_abs=float(err.max()),allclose=True))
a.out.write_text(json.dumps(dict(scope='Real-code GPU ADC versus independent CPU float64 reference arithmetic smoke only',rows=rows),indent=2));print(json.dumps(rows))
