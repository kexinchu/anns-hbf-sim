"""Execute pinned donor and actual EventLab profiles; NOT a device calibration."""
import hashlib, json, pathlib, subprocess, sys, tempfile
PIN = '8ab183cc511770649c084eb58b048aabfc60afbc'
SHA = 'f9a1b25aed6d4a1601e500d35fb27dc5b172070d773760cf97f8f2aeffecb27b'

def check(rows):
    if len(rows) != 3: raise ValueError('three grades required')
    for grade, row in enumerate(rows, 1):
        expected = [grade, (8,16,32)[grade-1], (8,16,16)[grade-1],
                    (48,94,188)[grade-1], (48,96,192)[grade-1]]
        if row != expected: raise ValueError('unexpected source profile')

def derived(rows):
    check(rows)
    result=[]
    for grade, lane, maximum_channels, local, donor in rows:
        for count in (64,256,4096):
            # Pure analytical normalization, not either simulator's scheduler.
            local_ps=(count*1000+local-1)//local
            donor_ps=(count*1000+donor-1)//donor
            result.append(dict(grade=grade, payload_bytes=count,
                eventlab_ps=local_ps, hbfsim_ps=donor_ps,
                eventlab_max_GBps=local*maximum_channels,
                hbfsim_max_GBps=donor*maximum_channels))
    return result

def main():
    donor, overlay, out = map(pathlib.Path, sys.argv[1:])
    if hashlib.sha256(donor.read_bytes()).hexdigest()!=SHA:
        raise ValueError('donor bytes differ from pinned upstream source')
    out.mkdir(parents=True, exist_ok=False)
    source=r'''
#include "hbf_standard.hpp"
#include "hbf_eventlab/architecture/ucie_profile.hpp"
#include <iostream>
int main() {
 for (unsigned g=1;g<=3;++g) {
  auto a=hbf_eventlab::ucie_speed_profile(static_cast<hbf_eventlab::UcieSpeedGrade>(g));
  auto b=hbfsim::physical::hbf::speed_grade(g);
  if(a.gt_per_second!=b.lane_rate_GTs || a.max_modules!=b.maximum_channels) return 2;
  std::cout<<g<<" "<<a.gt_per_second<<" "<<a.max_modules<<" "
           <<a.effective_gbytes_per_second<<" "<<b.payload_GBps_per_channel<<"\n";
 }
 for(unsigned g: {0u,4u,4294967295u}) {
  bool a=false,b=false;
  try{(void)hbf_eventlab::ucie_speed_profile(static_cast<hbf_eventlab::UcieSpeedGrade>(g));}
  catch(const std::invalid_argument&){a=true;}
  try{(void)hbfsim::physical::hbf::speed_grade(g);}
  catch(const std::invalid_argument&){b=true;}
  if(!a||!b) return 3;
 }
}
'''
    (out/'probe.cpp').write_text(source)
    with tempfile.TemporaryDirectory() as tmp:
        exe=str(pathlib.Path(tmp)/'probe')
        cmd=['c++','-std=c++17','-I'+str(donor.parent.resolve()),
             '-I'+str((overlay/'include').resolve()),str(out/'probe.cpp'),
             str(overlay/'src/architecture/ucie_profile.cpp'),'-o',exe]
        subprocess.run(cmd,check=True,capture_output=True,text=True)
        r=subprocess.run([exe],check=True,capture_output=True,text=True)
    (out/'stdout.txt').write_text(r.stdout)
    rows=[list(map(int,line.split())) for line in r.stdout.splitlines()]
    result=dict(upstream_commit=PIN, donor_sha256=SHA, profiles=rows,
        analytical_normalization=derived(rows), invalid_grade_checks=6,
        hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False,
        fit_cases=[], scope='executed profile functions; analytical serialization only')
    paths=[donor,overlay/'include/hbf_eventlab/architecture/ucie_profile.hpp',
           overlay/'src/architecture/ucie_profile.cpp',overlay/'include/hbf_eventlab/common/types.hpp']
    result['source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: three actual profile pairs, six invalid-grade checks; no calibration claim')
if __name__=='__main__': main()
