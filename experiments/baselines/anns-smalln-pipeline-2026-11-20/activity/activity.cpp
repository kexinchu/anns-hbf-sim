// CUDA 12.4 installed header explicitly maps CONCURRENT_KERNEL -> Kernel9,
// MEMCPY -> Memcpy5. Runtime API-version equality is required before enabling.
#include <cupti.h>
#include <cupti_activity.h>
#include <cupti_version.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <mutex>
#include <atomic>
#include <string>
#include <cxxabi.h>
static_assert(CUPTI_API_VERSION == 22, "Re-audit activity record layouts for another header version");
namespace {
std::mutex lock;
FILE* sink=nullptr;
bool enabled_kernel=false,enabled_copy=false,used=false;
std::atomic<unsigned long long> kernels{0},copies{0},drops{0},errors{0},invalid{0};
std::string escape(const char* s){
 std::string o="\"";if(s)for(const unsigned char* p=(const unsigned char*)s;*p;++p){
  switch(*p){case '"':o+="\\\"";break;case '\\':o+="\\\\";break;case '\n':o+="\\n";break;case '\r':o+="\\r";break;case '\t':o+="\\t";break;default:if(*p<32){char b[7];std::snprintf(b,sizeof(b),"\\u%04x",unsigned(*p));o+=b;}else o+=char(*p);}
 }return o+"\"";
}
void error(CUptiResult rc,const char* op){
 if(rc==CUPTI_SUCCESS)return;errors++;const char* text=nullptr;cuptiGetResultString(rc,&text);
 std::lock_guard<std::mutex> guard(lock);
 if(sink){std::fprintf(sink,"{\"type\":\"error\",\"operation\":%s,\"status\":%d,\"message\":%s}\n",escape(op).c_str(),int(rc),escape(text).c_str());std::fflush(sink);}
}
void CUPTIAPI request(uint8_t** buffer,size_t* size,size_t* maxRecords){
 *size=8*1024*1024;*maxRecords=0;void* p=nullptr;
 if(posix_memalign(&p,64,*size)){*buffer=nullptr;*size=0;errors++;return;}*buffer=(uint8_t*)p;
}
void CUPTIAPI complete(CUcontext ctx,uint32_t stream,uint8_t* buffer,size_t,size_t validSize){
 CUpti_Activity* record=nullptr;
 while(validSize){
  CUptiResult rc=cuptiActivityGetNextRecord(buffer,validSize,&record);
  if(rc==CUPTI_ERROR_MAX_LIMIT_REACHED)break;
  if(rc!=CUPTI_SUCCESS){error(rc,"get_next_record");break;}
  std::lock_guard<std::mutex> guard(lock);
  if(!sink)continue;
  if(record->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL){
   const auto* k=reinterpret_cast<const CUpti_ActivityKernel9*>(record);
   kernels++;if(!k->start||!k->end||k->end<k->start)invalid++;
   int status=0;char* demangled=abi::__cxa_demangle(k->name,nullptr,nullptr,&status);
   std::fprintf(sink,"{\"type\":\"kernel\",\"name\":%s,\"demangled\":%s,\"start_ns\":%llu,\"end_ns\":%llu,\"device\":%u,\"context\":%u,\"stream\":%u,\"correlation\":%u,\"grid\":[%d,%d,%d],\"block\":[%d,%d,%d],\"registers_per_thread\":%u,\"static_shared_bytes\":%d,\"dynamic_shared_bytes\":%d,\"local_bytes_per_thread\":%u,\"graph_id\":%u,\"graph_node_id\":%llu}\n",
    escape(k->name).c_str(),escape(status==0?demangled:k->name).c_str(),(unsigned long long)k->start,(unsigned long long)k->end,k->deviceId,k->contextId,k->streamId,k->correlationId,k->gridX,k->gridY,k->gridZ,k->blockX,k->blockY,k->blockZ,unsigned(k->registersPerThread),k->staticSharedMemory,k->dynamicSharedMemory,k->localMemoryPerThread,k->graphId,(unsigned long long)k->graphNodeId);
   std::free(demangled);
  }else if(record->kind==CUPTI_ACTIVITY_KIND_MEMCPY){
   const auto* m=reinterpret_cast<const CUpti_ActivityMemcpy5*>(record);copies++;if(!m->start||!m->end||m->end<m->start)invalid++;
   std::fprintf(sink,"{\"type\":\"memcpy\",\"bytes\":%llu,\"copy_kind\":%u,\"source_kind\":%u,\"destination_kind\":%u,\"start_ns\":%llu,\"end_ns\":%llu,\"device\":%u,\"context\":%u,\"stream\":%u,\"correlation\":%u}\n",(unsigned long long)m->bytes,unsigned(m->copyKind),unsigned(m->srcKind),unsigned(m->dstKind),(unsigned long long)m->start,(unsigned long long)m->end,m->deviceId,m->contextId,m->streamId,m->correlationId);
  }else{std::fprintf(sink,"{\"type\":\"unexpected_activity_kind\",\"kind\":%d}\n",int(record->kind));errors++;}
 }
 size_t lost=0;CUptiResult rc=cuptiActivityGetNumDroppedRecords(ctx,stream,&lost);if(rc!=CUPTI_SUCCESS)error(rc,"dropped_records");drops+=lost;
 std::free(buffer);
}
int shutdown(){
 // Caller must synchronize the profiled stream/device before stop.
 if(enabled_kernel){error(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL),"disable_kernel");enabled_kernel=false;}
 if(enabled_copy){error(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY),"disable_memcpy");enabled_copy=false;}
 error(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED),"flush_all");
 std::lock_guard<std::mutex> guard(lock);
 if(sink){std::fprintf(sink,"{\"type\":\"summary\",\"kernel_records\":%llu,\"memcpy_records\":%llu,\"dropped_records\":%llu,\"invalid_timestamps\":%llu,\"errors\":%llu,\"complete\":%s}\n",kernels.load(),copies.load(),drops.load(),invalid.load(),errors.load(),errors==0&&drops==0&&invalid==0?"true":"false");std::fflush(sink);std::fclose(sink);sink=nullptr;}
 return errors||drops||invalid?1:0;
}
}
extern "C" int activity_start(const char* path){
 if(used||sink||!path||std::strncmp(path,"/dev/shm/kec23008-anns-smalln-pipeline-20261120/",std::strlen("/dev/shm/kec23008-anns-smalln-pipeline-20261120/"))!=0)return -1;
 used=true;sink=std::fopen(path,"wx");if(!sink)return -2;
 uint32_t runtime=0;CUptiResult rc=cuptiGetVersion(&runtime);if(rc!=CUPTI_SUCCESS){error(rc,"get_version");return shutdown();}
 std::fprintf(sink,"{\"type\":\"metadata\",\"compile_cupti_api\":%u,\"runtime_cupti_api\":%u,\"kernel_layout\":\"CUpti_ActivityKernel9\",\"memcpy_layout\":\"CUpti_ActivityMemcpy5\",\"scope\":\"CUPTI activity timestamps/launch metadata only; no performance counters, DRAM traffic or achieved utilization\"}\n",CUPTI_API_VERSION,runtime);
 if(runtime!=CUPTI_API_VERSION){errors++;std::fprintf(sink,"{\"type\":\"error\",\"operation\":\"runtime_header_version_mismatch\"}\n");return shutdown();}
 rc=cuptiActivityRegisterCallbacks(request,complete);if(rc!=CUPTI_SUCCESS){error(rc,"register_callbacks");return shutdown();}
 rc=cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);if(rc!=CUPTI_SUCCESS){error(rc,"enable_concurrent_kernel");return shutdown();}enabled_kernel=true;
 rc=cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);if(rc!=CUPTI_SUCCESS){error(rc,"enable_memcpy");return shutdown();}enabled_copy=true;
 std::fflush(sink);return 0;
}
extern "C" int activity_mark(const char* label){
 if(!sink)return -1;uint64_t t=0;CUptiResult rc=cuptiGetTimestamp(&t);if(rc!=CUPTI_SUCCESS){error(rc,"mark_timestamp");return int(rc);}
 std::lock_guard<std::mutex> guard(lock);std::fprintf(sink,"{\"type\":\"host_marker\",\"label\":%s,\"timestamp_ns\":%llu}\n",escape(label).c_str(),(unsigned long long)t);return 0;
}
extern "C" int activity_stop(){if(!sink)return -1;return shutdown();}
