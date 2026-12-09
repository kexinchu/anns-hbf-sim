#include "nbr/nbr.h"
#include "distance.h"
#include <cstdlib>
#include <iostream>
#include <memory>
#include <omp.h>

// Calls the exact public native codec build API used by build_disk_index.
// Graph and on-disk raw-vector records are neither opened nor changed.
int main(int argc,char **argv) {
  if(argc!=5) {std::cerr<<"native_codecs BASE_FBIN PREFIX TYPE THREADS\n";return 2;}
  const int threads=std::atoi(argv[4]);
  if(threads<1) return 2;
  omp_set_num_threads(threads);
  std::unique_ptr<pipeann::AbstractNeighbor<float>> codec(pipeann::create_neighbor<float>(pipeann::Metric::L2,argv[3]));
  if(!codec) return 3;
  codec->build(argv[2],argv[1],32);
  std::cout<<"Native navigation codec complete: "<<argv[3]<<" "<<argv[2]<<"\n";
}
