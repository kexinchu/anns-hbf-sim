// Fixed cuVS26.02 CAGRA contract: exact ascending top10 of256 FP32 scores.
// No change to traversal, scores, duplicate handling, candidate count or storage.
__global__ void small_topk(uint32_t k,uint32_t batch,uint32_t n,const uint32_t*x,uint32_t ldx,const uint32_t*ids,uint32_t ldi,uint32_t*y,uint32_t ldy,uint32_t*out,uint32_t ldo,uint8_t*,uint32_t*,bool){
 const int q=blockIdx.x,t=threadIdx.x,lane=t&31,warp=t>>5;
 float a=((const float*)x)[q*ldx+t],b=((const float*)x)[q*ldx+t+128];
 __shared__ float scores[4];__shared__ uint32_t positions[4],winner;
 for(int j=0;j<10;j++){
  float v=a;uint32_t p=t;if(b<v){v=b;p=t+128;}
  for(int off=16;off;off>>=1){float z=__shfl_down_sync(0xffffffff,v,off);uint32_t u=__shfl_down_sync(0xffffffff,p,off);if(z<v||(z==v&&u<p)){v=z;p=u;}}
  if(lane==0){scores[warp]=v;positions[warp]=p;}__syncthreads();
  if(t==0){float best=scores[0];uint32_t pos=positions[0];for(int i=1;i<4;i++)if(scores[i]<best||(scores[i]==best&&positions[i]<pos)){best=scores[i];pos=positions[i];}winner=pos;((float*)y)[q*ldy+j]=best;out[q*ldo+j]=ids[q*ldi+pos];}
  __syncthreads();if(winner==t)a=__int_as_float(0x7f800000);if(winner==t+128)b=__int_as_float(0x7f800000);
 }
}
__global__ void snapshot_candidates(const float*s,const uint32_t*i,float*d,uint32_t*di,int ns,int ni){int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<ns)d[t]=s[t];if(t<ni)di[t]=i[t];}
struct SelectionInput{const float*scores=nullptr;const uint32_t*ids=nullptr;int n=0,ldx=0,ldi=0;float*host_scores=nullptr;uint32_t*host_ids=nullptr;float*device_scores=nullptr;uint32_t*device_ids=nullptr;};
SelectionInput configure_selection(cudaGraph_t graph,int B,bool replace){
 size_t count=0;CK(cudaGraphGetNodes(graph,nullptr,&count));std::vector<cudaGraphNode_t> nodes(count);CK(cudaGraphGetNodes(graph,nodes.data(),&count));SelectionInput input;int found=0;
 for(auto node:nodes){cudaGraphNodeType type;CK(cudaGraphNodeGetType(node,&type));if(type!=cudaGraphNodeTypeKernel)continue;cudaKernelNodeParams kp;CK(cudaGraphKernelNodeGetParams(node,&kp));if(kp.blockDim.x!=1024||kp.sharedMemBytes!=0)continue;
  auto a=kp.kernelParams;auto u=[&](int i){return *static_cast<uint32_t*>(a[i]);};
  if(u(0)!=10||u(1)!=(uint32_t)B||u(2)!=256||!*(bool*)a[13])throw std::runtime_error("unexpected native selector ABI/shape");
  input={*(const float**)a[3],*(const uint32_t**)a[5],256,(int)u(4),(int)u(6)};
  if(getenv("CHECK_SELECTOR")){
   CK(cudaMallocHost(&input.host_scores,B*input.ldx*4));CK(cudaMallocHost(&input.host_ids,B*input.ldi*4));
   CK(cudaMalloc(&input.device_scores,B*input.ldx*4));CK(cudaMalloc(&input.device_ids,B*input.ldi*4));
   size_t nd=0;CK(cudaGraphNodeGetDependencies(node,nullptr,&nd));std::vector<cudaGraphNode_t> deps(nd);CK(cudaGraphNodeGetDependencies(node,deps.data(),&nd));cudaGraphNode_t cs;
   int ns=B*input.ldx,ni=B*input.ldi;void* args[]={&input.scores,&input.ids,&input.device_scores,&input.device_ids,&ns,&ni};cudaKernelNodeParams snap{};snap.func=(void*)snapshot_candidates;snap.gridDim=dim3((std::max(ns,ni)+127)/128);snap.blockDim=dim3(128);snap.kernelParams=args;
   CK(cudaGraphAddKernelNode(&cs,graph,deps.data(),nd,&snap));CK(cudaGraphAddDependencies(graph,&cs,&node,1));
  }
  if(replace){kp.func=(void*)small_topk;kp.blockDim=dim3(128);kp.sharedMemBytes=0;CK(cudaGraphKernelNodeSetParams(node,&kp));}found++;
 }
 if(found!=1)throw std::runtime_error("expected exactly one final selector");return input;
}
void check_selection(SelectionInput in,int B,const uint32_t*answer){
 CK(cudaMemcpy(in.host_scores,in.device_scores,B*in.ldx*4,cudaMemcpyDeviceToHost));CK(cudaMemcpy(in.host_ids,in.device_ids,B*in.ldi*4,cudaMemcpyDeviceToHost));std::vector<float> scores(in.host_scores,in.host_scores+B*in.ldx);std::vector<uint32_t> ids(in.host_ids,in.host_ids+B*in.ldi);
 for(int q=0;q<B;q++){std::vector<float> sorted(scores.begin()+q*in.ldx,scores.begin()+q*in.ldx+in.n);std::sort(sorted.begin(),sorted.end());std::vector<bool> used(in.n,false);
  for(int j=0;j<10;j++){bool match=false;for(int i=0;i<in.n;i++)if(!used[i]&&ids[q*in.ldi+i]==answer[q*10+j]&&scores[q*in.ldx+i]==sorted[j]){used[i]=true;match=true;break;}if(!match)throw std::runtime_error("exact intermediate top-k check failed");}
 }
}
