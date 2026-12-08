#include "pq.h"
#include "partition.h"
#include <iostream>
int main(int argc,char**argv){
 if(argc!=4)return 2;std::string prefix=argv[2];unsigned chunks=atoi(argv[3]);
 size_t n,d;float*data;
 gen_random_slice<float>(argv[1],0.01,data,n,d);
 std::cout<<"TRAIN N="<<n<<" D="<<d<<" PQ_BYTES="<<chunks<<std::endl;
 diskann::generate_pq_pivots(data,n,d,256,chunks,15,prefix+"_pq_pivots.bin",false);
 delete[]data;
 diskann::generate_pq_data_from_pivots<float>(argv[1],256,chunks,prefix+"_pq_pivots.bin",prefix+"_pq_compressed.bin",false);
 std::cout<<"PQ_DONE"<<std::endl;
}
