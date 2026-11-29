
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
