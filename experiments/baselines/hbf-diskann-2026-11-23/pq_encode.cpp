#include "pq.h"
int main(int argc,char**argv){
 if(argc!=3)return 2;
 std::string prefix=argv[2];
 diskann::generate_pq_data_from_pivots<float>(argv[1],256,64,prefix+"_pq_pivots.bin",prefix+"_pq_compressed.bin",false);
}
