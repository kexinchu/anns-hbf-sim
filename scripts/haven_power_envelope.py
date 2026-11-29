"""Necessary power/interface bounds, not a hardware or scheduling simulator."""
from fractions import Fraction as F

def positive(value):
 if isinstance(value,bool):raise ValueError('boolean is not a quantity')
 try:v=F(str(value))
 except (ValueError,ZeroDivisionError):raise ValueError('finite rational quantity required')
 if v<=0:raise ValueError('positive quantity required')
 return v

def bandwidth_cap(energy_pJ_per_bit,power_W,interface_GBps):
 # GB/s uses decimal bytes, pJ/bit uses 1e-12 J: P = E * 8 * B / 1000.
 # Ignoring all other power gives an upper bound, never attainable throughput.
 energy,power,interface=map(positive,(energy_pJ_per_bit,power_W,interface_GBps))
 return min(interface,power*1000/(8*energy))

def interval(values):
 if not isinstance(values,list) or len(values)!=2:raise ValueError('two interval endpoints required')
 low,high=map(positive,values)
 if low>high:raise ValueError('reversed interval')
 return low,high

def audit(document):
 if document['fit_performed'] is not False:raise ValueError('validation intervals cannot be fitted')
 power=positive(document['stack_power_W']);cap=positive(document['interface_cap_GBps'])
 expected={(k,b) for k in (1,2,4) for b in (64,128,256,512,1024)};seen=set();rows=[]
 for row in document['rows']:
  key=row['page_KiB'],row['blocks']
  if key not in expected or key in seen:raise ValueError('missing/duplicate/unsupported figure point')
  seen.add(key);el,eh=interval(row['energy_pJ_per_bit']);bl,bh=interval(row['internal_power_limited_GBps']);ll,lh=interval(row['read_latency_ns'])
  # Even the most favorable endpoints must not exceed total stack power.
  # Passing means consistency is possible, NOT equality or calibration.
  low_power=el*bl*8/1000;high_power=eh*bh*8/1000
  if low_power>power:raise ValueError('read energy alone exceeds stack power')
  rows.append(dict(page_KiB=key[0],blocks=key[1],read_only_power_W=[str(low_power),str(high_power)],
   conservative_interface_upper_GBps=str(min(cap,bh,bandwidth_cap(el,power,cap))),
   internal_definitely_exceeds_interface=bl>cap,latency_ns=[str(ll),str(lh)]))
 if seen!=expected:raise ValueError('incomplete figure grid')
 return dict(points=rows,fit_performed=False,hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False)

if __name__=='__main__':
 import json,pathlib,sys
 src,out=map(pathlib.Path,sys.argv[1:]);out.write_text('{"valid":false,"performance_ready":false}\n')
 result=audit(json.loads(src.read_text()));out.write_text(json.dumps(result,indent=2)+'\n')
