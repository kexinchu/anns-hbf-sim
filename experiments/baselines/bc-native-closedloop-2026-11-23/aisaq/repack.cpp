// Thin CLI over official AiSAQ create_disk_layout, same saved graph and PQ codes.
// Arguments: base.fbin graph.mem.index new_prefix inline_pq rearrange threads.
#include <immintrin.h>
#include "disk_utils.h"
#include <string>
#include <cstdlib>
#include <iostream>
int main(int argc,char**argv) {
  if(argc!=7) {std::cerr<<"base graph new_prefix inline_pq rearrange threads\n";return 2;}
  std::string prefix=argv[3];
  diskann::create_disk_layout<float>(argv[1],argv[2],prefix+"_disk.index", "",prefix,
    diskann::Metric::L2,std::stoi(argv[4]),std::stoi(argv[5])!=0,std::stoul(argv[6]));
  return 0;
}
