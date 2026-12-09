#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <numeric>
#include <stdexcept>
void ck(CUresult x,const char*s){const char*n="",*d="";cuGetErrorName(x,&n);cuGetErrorString(x,&d);printf("api=%s result=%d name=%s detail=%s\n",s,int(x),n?n:"",d?d:"");fflush(stdout);if(x!=CUDA_SUCCESS)throw std::runtime_error(s);}
#define C(x) ck(x,#x)
__global__ void copy_kernel(const unsigned* in,unsigned*out,size_t n){for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)out[i]=in[i];}
int main(){
 CUdevice dev;CUdeviceptr va=0;CUmemGenericAllocationHandle hd=0,hh=0;size_t g=0;bool md=false,mh=false;unsigned*out=nullptr;
 try{
 C(cuInit(0));C(cuDeviceGet(&dev,0));int vmm=0,host=0,numa=-1;C(cuDeviceGetAttribute(&vmm,CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,dev));C(cuDeviceGetAttribute(&host,CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,dev));C(cuDeviceGetAttribute(&numa,CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,dev));
 printf("device_vmm=%d host_numa_vmm=%d host_numa_id=%d\n",vmm,host,numa);fflush(stdout);
 if(!vmm||!host||numa<0){printf("SUPPORTED=false reason=required_capability_unavailable\n");return 3;}
 if(cudaFree(0)!=cudaSuccess)throw std::runtime_error("cuda context");
 CUmemAllocationProp pd{},ph{};pd.type=ph.type=CU_MEM_ALLOCATION_TYPE_PINNED;pd.location={CU_MEM_LOCATION_TYPE_DEVICE,dev};ph.location={CU_MEM_LOCATION_TYPE_HOST_NUMA,numa};size_t gd,gh;
 C(cuMemGetAllocationGranularity(&gd,&pd,CU_MEM_ALLOC_GRANULARITY_MINIMUM));C(cuMemGetAllocationGranularity(&gh,&ph,CU_MEM_ALLOC_GRANULARITY_MINIMUM));g=std::lcm(gd,gh);printf("device_granularity=%zu host_granularity=%zu chosen=%zu device_bytes=%zu host_bytes=%zu\n",gd,gh,g,g,g);if(g>64*1024*1024)throw std::runtime_error("unexpected huge granularity");
 C(cuMemCreate(&hd,g,&pd,0));C(cuMemCreate(&hh,g,&ph,0));C(cuMemAddressReserve(&va,2*g,g,0,0));C(cuMemMap(va,g,0,hd,0));md=true;C(cuMemMap(va+g,g,0,hh,0));mh=true;
 CUmemAccessDesc access{};access.location=pd.location;access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;C(cuMemSetAccess(va,2*g,&access,1));
 std::vector<unsigned>input(2*g/4),output(input.size());for(size_t i=0;i<input.size();i++)input[i]=unsigned(i*2654435761u+17);
 C(cuMemcpyHtoD(va,input.data(),2*g));if(cudaMalloc(&out,2*g)!=cudaSuccess)throw std::runtime_error("output allocation");copy_kernel<<<64,256>>>((const unsigned*)va,out,input.size());if(cudaDeviceSynchronize()!=cudaSuccess)throw std::runtime_error("mixed pointer kernel failed");if(cudaMemcpy(output.data(),out,2*g,cudaMemcpyDeviceToHost)!=cudaSuccess)throw std::runtime_error("output copy");if(input!=output)throw std::runtime_error("data mismatch");printf("SUPPORTED=true kernel_equal=true immutable_mixed_VA=true managed_memory=false\n");
 cudaFree(out);C(cuMemUnmap(va,g));C(cuMemUnmap(va+g,g));C(cuMemAddressFree(va,2*g));C(cuMemRelease(hd));C(cuMemRelease(hh));return 0;
 }catch(const std::exception&e){printf("SUPPORTED=false stage=%s\n",e.what());if(out)cudaFree(out);if(md)cuMemUnmap(va,g);if(mh)cuMemUnmap(va+g,g);if(va)cuMemAddressFree(va,2*g);if(hd)cuMemRelease(hd);if(hh)cuMemRelease(hh);return 2;}
}
