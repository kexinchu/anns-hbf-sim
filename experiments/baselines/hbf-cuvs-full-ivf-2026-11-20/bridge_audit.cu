#include "bridge.cu"
#include <raft/linalg/gemm.cuh>
#include <cuvs/selection/select_k.hpp>
#include <rmm/device_uvector.hpp>
// Replay the exact coarse-stage operations in official v26.02.00 search source.
// This is an audit only, never substituted into timed ivf_flat::search.
extern "C" int audit_routes(void*h,const float*q,uint32_t*out,int B){try{
 auto*c=(Context*)h;rmm::device_uvector<float> scores(B*4096,c->st),vals(B*256,c->st);float alpha=1.f,beta=0.f;
 raft::linalg::gemm(c->res,true,false,4096,B,200,&alpha,c->idx->centers().data_handle(),200,q,200,&beta,scores.data(),4096,c->st);
 cuvs::selection::select_k(c->res,raft::make_device_matrix_view<const float,I>(scores.data(),B,4096),std::nullopt,raft::make_device_matrix_view<float,I>(vals.data(),B,256),raft::make_device_matrix_view<uint32_t,I>(out,B,256),false);
 return 0;}catch(std::exception const&e){fprintf(stderr,"ROUTE AUDIT ERROR %s\n",e.what());return -1;}}
