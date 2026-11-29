"""Independent coaxial-series reference; retain the donor's unresolved discrepancy."""
import copy,json,math,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
base=ROOT/'calibration/3dfpim-sensitivity-v1'

def reference(length_nm):
 # Sum voltage drops across four cylindrical dielectric shells per unit charge.
 radii=[40,42,45,49,54];relative_eps=[5.3,7.5,4.2,5.7]
 return 2*math.pi*8.85e-12*(length_nm*1e-9)/sum(math.log(b/a)/eps for a,b,eps in zip(radii,radii[1:],relative_eps))

def audit(data):
 if set(data)!={'base','tr_length_double','wl_length_double'}:raise ValueError('case set')
 for label,wl in [('base',30),('tr_length_double',30),('wl_length_double',60)]:
  row=data[label]
  if set(row)!={'-flCapGc','-trCapGc'}:raise ValueError('capacitance set')
  for key,value in row.items():
   if type(value) not in (int,float) or not math.isfinite(value) or value<=0:raise ValueError('invalid capacitance')
   if not math.isclose(value,reference(wl),rel_tol=1e-12,abs_tol=0):raise ValueError('donor equation changed')
 # The current donor follows WL length for BOTH terms. This is a finding, not approval.
 return {'tr_length_has_no_effect':data['base']==data['tr_length_double'],
         'tr_cap_matches_declared_tr_length':[math.isclose(data[label]['-trCapGc'],reference(tr),rel_tol=1e-12,abs_tol=0) for label,tr in [('base',30),('tr_length_double',60),('wl_length_double',30)]]}

if __name__=='__main__':
 data={}
 for label in ['base','tr_length_double','wl_length_double']:
  if json.loads((base/label/'status.json').read_text())!={'exit':0}:raise ValueError('execution failure')
  data[label]={key:float(value) for line in (base/label/'config/parasitic.cfg').read_text().splitlines() if ':' in line for key,value in [line.split(':',1)] if key in ['-flCapGc','-trCapGc']}
 report=audit(data)
 assert report==dict(tr_length_has_no_effect=True,tr_cap_matches_declared_tr_length=[True,False,False])
 # All six emitted files are unchanged when only L_g_tr changes, not just this term.
 paths=list((base/'base/config').iterdir());assert len(paths)==6
 for path in paths:assert path.read_bytes()==(base/'tr_length_double/config'/path.name).read_bytes()
 negative=0
 for label in data:
  for key in data[label]:
   for value in [data[label][key]*2,0,float('nan'),True]:
    bad=copy.deepcopy(data);bad[label][key]=value
    try:audit(bad)
    except ValueError:negative+=1
    else:raise AssertionError('corruption accepted')
 print(json.dumps(dict(independent_equation_comparisons=6,negative_checks=negative,**report,calibration_accepted=False,fit_performed=False,performance_ready=False)))
